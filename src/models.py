"""Data models for Clinical Trials RAG Assistant."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class FetchConfig:
    """Configuration for fetching clinical trials from ClinicalTrials.gov API."""
    
    condition: str = "Alzheimer"
    min_start_year: str = "2025"
    max_start_year: str = "2026"
    location_country: str | None = None  # Optional location filter
    page_size: int = 100
    max_retries: int = 3
    base_delay: float = 1.0


@dataclass
class NormalizedTrial:
    """Normalized representation of a clinical trial."""
    
    nct_id: str
    title: str
    study_type: str
    phase: str | None
    recruitment_status: str
    age_range: str
    locations: list[str]
    brief_summary: str
    detailed_description: str
    inclusion_criteria: list[str]
    exclusion_criteria: list[str]
    primary_outcomes: list[str]
    secondary_outcomes: list[str]
    sponsor: str
    start_date: str
    completion_date: str | None
    interventions: list[str]


@dataclass
class TrialChunk:
    """A semantic chunk of a clinical trial document."""
    
    chunk_id: str
    nct_id: str
    section_type: Literal["overview", "description", "eligibility", "outcomes"]
    content: str
    metadata: dict


@dataclass
class SearchResult:
    """Result from a vector similarity search."""
    
    chunk: TrialChunk
    score: float


@dataclass
class Citation:
    """Citation reference for a clinical trial."""
    
    nct_id: str
    title: str
    section_type: str


@dataclass
class QueryResponse:
    """Response to a user query with answer and citations."""
    
    answer: str
    citations: list[Citation]
