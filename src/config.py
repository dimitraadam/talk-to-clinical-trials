"""Configuration module for Clinical Trials RAG Assistant.

Loads configuration from environment variables and provides default values.
"""

import os
from dataclasses import dataclass


@dataclass
class Config:
    """Application configuration loaded from environment variables."""
    
    # Google API key (required)
    google_api_key: str
    
    # Embedding model
    embedding_model: str = "gemini-embedding-001"

    # LLM model for query responses
    llm_model: str = "gemini-2.5-flash"
    
    # ChromaDB collection name
    collection_name: str = "clinical_trials"
    
    # FetchConfig defaults
    fetch_condition: str = "Alzheimer"
    fetch_min_start_year: str = "2025"
    fetch_max_start_year: str = "2026"
    fetch_location_country: str | None = None  # Optional
    fetch_page_size: int = 100
    fetch_max_retries: int = 3
    fetch_base_delay: float = 1.0


def load_config() -> Config:
    """Load configuration from environment variables.
    
    Returns:
        Config object with values from environment or defaults.
        
    Raises:
        ValueError: If required environment variables are missing.
    """
    google_api_key = os.environ.get("GOOGLE_API_KEY")
    
    if not google_api_key:
        raise ValueError(
            "GOOGLE_API_KEY environment variable is required. "
            "Get a free API key from https://aistudio.google.com"
        )
    
    # Location is optional - empty string or missing means no filter
    location = os.environ.get("FETCH_LOCATION_COUNTRY", "")
    location_country = location if location else None
    
    return Config(
        google_api_key=google_api_key,
        embedding_model=os.environ.get("EMBEDDING_MODEL", "gemini-embedding-001"),
        llm_model=os.environ.get("LLM_MODEL", "gemini-2.5-flash"),
        collection_name=os.environ.get("COLLECTION_NAME", "clinical_trials"),
        fetch_condition=os.environ.get("FETCH_CONDITION", "Alzheimer"),
        fetch_min_start_year=os.environ.get("FETCH_MIN_START_YEAR", "2025"),
        fetch_max_start_year=os.environ.get("FETCH_MAX_START_YEAR", "2026"),
        fetch_location_country=location_country,
        fetch_page_size=int(os.environ.get("FETCH_PAGE_SIZE", "100")),
        fetch_max_retries=int(os.environ.get("FETCH_MAX_RETRIES", "3")),
        fetch_base_delay=float(os.environ.get("FETCH_BASE_DELAY", "1.0")),
    )
