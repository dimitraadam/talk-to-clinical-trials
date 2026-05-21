"""Trial Fetcher for ClinicalTrials.gov API."""

import logging
import time
from datetime import datetime
from typing import Any, Callable

import requests

from models import FetchConfig

logger = logging.getLogger(__name__)


class TrialFetcher:
    """Fetches clinical trial data from ClinicalTrials.gov API."""

    API_BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
    HOMEPAGE_URL = "https://clinicaltrials.gov"

    def __init__(self, config: FetchConfig | None = None):
        """Initialize fetcher with configuration.
        
        Args:
            config: Fetch configuration. Uses defaults if not provided.
        """
        self.config = config or FetchConfig()
        self._session: requests.Session | None = None

    def _get_session(self) -> requests.Session:
        """Get or create a requests session with cookie warm-up.
        
        Returns:
            Configured requests.Session with cookies from homepage.
        """
        if self._session is None:
            self._session = requests.Session()
            self._session.headers.update({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0 Safari/537.36",
                "Accept": "application/json",
            })
            # Cookie warm-up: visit homepage to get session cookies
            try:
                self._session.get(self.HOMEPAGE_URL, timeout=10)
                logger.debug("Cookie warm-up completed")
            except requests.exceptions.RequestException as e:
                logger.warning(f"Cookie warm-up failed (non-fatal): {e}")
        return self._session

    def fetch_all_trials(self) -> list[dict]:
        """Fetch all trials matching criteria with pagination.
        
        Returns:
            List of all trial dictionaries from all pages.
        """
        all_trials: list[dict] = []
        page_token: str | None = None

        while True:
            trials, next_token = self._retry_with_backoff(
                lambda token=page_token: self._fetch_page(token)
            )
            all_trials.extend(trials)

            if next_token is None:
                break
            page_token = next_token

        return all_trials

    def _fetch_page(self, page_token: str | None) -> tuple[list[dict], str | None]:
        """Fetch a single page of results.
        
        Args:
            page_token: Token for the next page, or None for first page.
            
        Returns:
            Tuple of (list of trials, next page token or None if last page).
        """
        params = self._build_query_params(page_token)
        session = self._get_session()

        response = session.get(self.API_BASE_URL, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()

        trials = data.get("studies", [])
        next_token = data.get("nextPageToken")

        return trials, next_token

    def _build_query_params(self, page_token: str | None) -> dict[str, Any]:
        """Build query parameters for the API request.
        
        Args:
            page_token: Token for pagination, or None for first page.
            
        Returns:
            Dictionary of query parameters.
        """
        params: dict[str, Any] = {
            "format": "json",
            "query.cond": self.config.condition,
            "filter.advanced": f"AREA[StartDate]RANGE[{self.config.min_start_year}-01-01,{self.config.max_start_year}-12-31]",
            "pageSize": self.config.page_size,
        }
        
        # Add optional location filter
        if self.config.location_country:
            params["query.locn"] = self.config.location_country

        if page_token:
            params["pageToken"] = page_token

        return params

    def _retry_with_backoff(self, func: Callable[[], Any]) -> Any:
        """Execute function with exponential backoff retry logic.
        
        Args:
            func: Function to execute.
            
        Returns:
            Result of the function call.
            
        Raises:
            Exception: If all retries are exhausted.
        """
        last_exception: Exception | None = None

        for attempt in range(self.config.max_retries):
            try:
                return func()
            except requests.exceptions.RequestException as e:
                last_exception = e
                delay = self.config.base_delay * (2 ** attempt)
                
                logger.warning(
                    f"API request failed (attempt {attempt + 1}/{self.config.max_retries}): {e}. "
                    f"Retrying in {delay:.1f}s..."
                )
                
                if attempt < self.config.max_retries - 1:
                    time.sleep(delay)

        # All retries exhausted - log error with timestamp and details
        timestamp = datetime.now().isoformat()
        error_msg = f"[{timestamp}] All {self.config.max_retries} retries exhausted. Last error: {last_exception}"
        logger.error(error_msg)
        
        raise last_exception  # type: ignore[misc]

    def close(self) -> None:
        """Close the session and release resources."""
        if self._session is not None:
            self._session.close()
            self._session = None
