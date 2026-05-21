"""Unit tests for TrialFetcher."""

import pytest
from unittest.mock import patch, MagicMock
import requests

from src.trial_fetcher import TrialFetcher
from src.models import FetchConfig


class TestTrialFetcher:
    """Tests for TrialFetcher class."""

    def test_init_with_default_config(self):
        """Test initialization with default configuration."""
        fetcher = TrialFetcher()
        assert fetcher.config.condition == "Alzheimer"
        assert fetcher.config.location_country == "France"
        assert fetcher.config.max_retries == 3

    def test_init_with_custom_config(self):
        """Test initialization with custom configuration."""
        config = FetchConfig(
            condition="Cancer",
            location_country="Germany",
            max_retries=5
        )
        fetcher = TrialFetcher(config)
        assert fetcher.config.condition == "Cancer"
        assert fetcher.config.location_country == "Germany"
        assert fetcher.config.max_retries == 5

    def test_build_query_params_first_page(self):
        """Test query parameter construction for first page."""
        fetcher = TrialFetcher()
        params = fetcher._build_query_params(None)

        assert params["query.cond"] == "Alzheimer"
        assert "filter.advanced" in params
        assert "2025" in params["filter.advanced"]
        assert "pageToken" not in params

    def test_build_query_params_with_page_token(self):
        """Test query parameter construction with page token."""
        fetcher = TrialFetcher()
        params = fetcher._build_query_params("next_page_token_123")

        assert params["pageToken"] == "next_page_token_123"

    def test_build_query_params_with_location(self):
        """Test query parameter construction with optional location."""
        config = FetchConfig(location_country="France")
        fetcher = TrialFetcher(config)
        params = fetcher._build_query_params(None)

        assert params["query.locn"] == "France"

    def test_build_query_params_without_location(self):
        """Test query parameter construction without location filter."""
        config = FetchConfig(location_country=None)
        fetcher = TrialFetcher(config)
        params = fetcher._build_query_params(None)

        assert "query.locn" not in params

    @patch('requests.Session.get')
    def test_fetch_page_success(self, mock_get):
        """Test successful single page fetch."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "studies": [{"nctId": "NCT12345678"}],
            "nextPageToken": "token123"
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        fetcher = TrialFetcher()
        trials, next_token = fetcher._fetch_page(None)

        assert len(trials) == 1
        assert trials[0]["nctId"] == "NCT12345678"
        assert next_token == "token123"

    @patch('requests.Session.get')
    def test_fetch_page_last_page(self, mock_get):
        """Test fetching last page (no next token)."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "studies": [{"nctId": "NCT87654321"}],
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        fetcher = TrialFetcher()
        trials, next_token = fetcher._fetch_page(None)

        assert len(trials) == 1
        assert next_token is None

    def test_retry_with_backoff_success_first_try(self):
        """Test retry logic succeeds on first attempt."""
        fetcher = TrialFetcher()
        result = fetcher._retry_with_backoff(lambda: "success")
        assert result == "success"

    @patch('time.sleep')
    def test_retry_with_backoff_success_after_retries(self, mock_sleep):
        """Test retry logic succeeds after failures."""
        fetcher = TrialFetcher(FetchConfig(max_retries=3, base_delay=1.0))
        
        call_count = 0
        def failing_then_success():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise requests.exceptions.RequestException("Connection failed")
            return "success"

        result = fetcher._retry_with_backoff(failing_then_success)
        assert result == "success"
        assert call_count == 3
        # Check exponential backoff delays: 1.0, 2.0
        assert mock_sleep.call_count == 2
        mock_sleep.assert_any_call(1.0)
        mock_sleep.assert_any_call(2.0)

    @patch('time.sleep')
    def test_retry_with_backoff_all_retries_exhausted(self, mock_sleep):
        """Test retry logic raises after all retries exhausted."""
        fetcher = TrialFetcher(FetchConfig(max_retries=3, base_delay=1.0))

        def always_fails():
            raise requests.exceptions.RequestException("Connection failed")

        with pytest.raises(requests.exceptions.RequestException):
            fetcher._retry_with_backoff(always_fails)

        # Should have slept between retries (max_retries - 1 times)
        assert mock_sleep.call_count == 2

    @patch('requests.Session.get')
    def test_fetch_all_trials_single_page(self, mock_get):
        """Test fetching all trials when only one page exists."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "studies": [{"nctId": "NCT12345678"}],
        }
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        fetcher = TrialFetcher()
        trials = fetcher.fetch_all_trials()

        assert len(trials) == 1
        assert trials[0]["nctId"] == "NCT12345678"

    @patch('requests.Session.get')
    def test_fetch_all_trials_multiple_pages(self, mock_get):
        """Test fetching all trials across multiple pages."""
        responses = [
            {"studies": [{"nctId": "NCT00000001"}], "nextPageToken": "token1"},
            {"studies": [{"nctId": "NCT00000002"}], "nextPageToken": "token2"},
            {"studies": [{"nctId": "NCT00000003"}]},
        ]
        
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.side_effect = responses
        mock_get.return_value = mock_response

        fetcher = TrialFetcher()
        trials = fetcher.fetch_all_trials()

        assert len(trials) == 3
        assert trials[0]["nctId"] == "NCT00000001"
        assert trials[1]["nctId"] == "NCT00000002"
        assert trials[2]["nctId"] == "NCT00000003"

    def test_get_session_creates_session(self):
        """Test that _get_session creates a session with proper headers."""
        fetcher = TrialFetcher()
        
        with patch('requests.Session.get') as mock_get:
            mock_get.return_value = MagicMock()
            session = fetcher._get_session()
            
            assert session is not None
            assert "User-Agent" in session.headers
            assert "Accept" in session.headers

    def test_close_session(self):
        """Test that close() properly closes the session."""
        fetcher = TrialFetcher()
        
        with patch('requests.Session.get') as mock_get:
            mock_get.return_value = MagicMock()
            fetcher._get_session()  # Create session
            
            assert fetcher._session is not None
            fetcher.close()
            assert fetcher._session is None
