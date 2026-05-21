# Design Document: Clinical Trials RAG Assistant

## Overview

This design document describes the architecture and implementation of a Retrieval-Augmented Generation (RAG) system for exploring Alzheimer's clinical trials. The system ingests data from ClinicalTrials.gov API, normalizes and indexes it for semantic search, and provides a conversational interface for researchers to query trial information.

### Key Design Decisions

1. **Python as primary language**: Python offers the best ecosystem for RAG applications with mature libraries for embeddings, vector stores, and LLM integration.

2. **LangChain for RAG orchestration**: Provides abstractions for document loading, chunking, embedding, and retrieval that accelerate development.

3. **ChromaDB as vector store**: Lightweight, embedded vector database suitable for MVP that supports metadata filtering without infrastructure overhead.

4. **Google Gemini for embeddings and LLM**: text-embedding-004 (768 dimensions) for embeddings and gemini-1.5-flash for response generation provide good quality with a generous free tier.

5. **Streamlit for UI**: Rapid prototyping of conversational interfaces with minimal frontend code.

6. **Semantic chunking by section**: Rather than fixed-size chunking, we chunk by logical sections (Overview, Description, Eligibility, Outcomes) to preserve context and enable section-based filtering.

7. **requests.Session for HTTP**: Using `requests` library with persistent sessions for cookie management and connection pooling, with cookie warm-up to handle ClinicalTrials.gov's anti-bot measures.

## Architecture

```mermaid
flowchart TB
    subgraph External
        API[ClinicalTrials.gov API]
        LLM[OpenAI API]
    end
    
    subgraph Data Ingestion
        Fetcher[Trial Fetcher]
        Normalizer[Data Normalizer]
        Chunker[Semantic Chunker]
        Embedder[Embedding Service]
    end
    
    subgraph Storage
        VectorDB[(ChromaDB)]
    end
    
    subgraph Query Processing
        QueryEngine[Query Engine]
        IntentDetector[Intent Detector]
        Retriever[Retriever]
        PromptBuilder[Prompt Builder]
    end
    
    subgraph Interface
        UI[Streamlit UI]
    end
    
    API --> Fetcher
    Fetcher --> Normalizer
    Normalizer --> Chunker
    Chunker --> Embedder
    Embedder --> VectorDB
    
    UI --> QueryEngine
    QueryEngine --> IntentDetector
    IntentDetector --> Retriever
    Retriever --> VectorDB
    Retriever --> PromptBuilder
    PromptBuilder --> LLM
    LLM --> UI
```

### Data Flow

1. **Ingestion Flow**: ClinicalTrials.gov API → Fetcher → Normalizer → Chunker → Embedder → ChromaDB
2. **Query Flow**: User Question → Intent Detection → Metadata Filter Construction → Vector Search → Context Assembly → LLM → Response with Citations

## Dependencies / HTTP Layer

The system uses `requests.Session` for all HTTP communication with ClinicalTrials.gov API. This approach provides:

### Session Management
- **Persistent sessions**: A single `requests.Session` instance is reused across all API calls, enabling connection pooling and cookie persistence.
- **Cookie warm-up**: Before making API calls, the session visits the ClinicalTrials.gov homepage to acquire session cookies. This helps avoid 403 Forbidden errors that can occur when the API detects requests without proper browser-like session state.

### Request Configuration
```python
session.headers.update({
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 ...",
    "Accept": "application/json",
})
```

### Timeout and Retry Strategy
- **Request timeout**: 30 seconds per request
- **Retry logic**: Exponential backoff with configurable max retries (default: 3)
- **Delay calculation**: `delay = base_delay * (2 ** attempt)` where base_delay defaults to 1.0 second

### Error Handling
All HTTP errors are caught via `requests.exceptions.RequestException`, which covers:
- Connection errors
- Timeout errors
- HTTP status errors (4xx, 5xx)
- SSL errors

## Components and Interfaces

### 1. Trial Fetcher (`trial_fetcher.py`)

Responsible for fetching clinical trial data from ClinicalTrials.gov API.

```python
@dataclass
class FetchConfig:
    condition: str = "Alzheimer"
    min_start_year: str = "2025"
    max_start_year: str = "2026"
    location_country: str | None = None  # Optional location filter
    page_size: int = 100
    max_retries: int = 3
    base_delay: float = 1.0

class TrialFetcher:
    def __init__(self, config: FetchConfig):
        """Initialize fetcher with configuration."""
        
    def fetch_all_trials(self) -> list[dict]:
        """Fetch all trials matching criteria with pagination."""
        
    def _fetch_page(self, page_token: str | None) -> tuple[list[dict], str | None]:
        """Fetch a single page of results. Returns trials and next page token."""
        
    def _retry_with_backoff(self, func: Callable) -> Any:
        """Execute function with exponential backoff retry logic."""
```

### 2. Data Normalizer (`normalizer.py`)

Transforms raw API responses into clean, LLM-friendly text format.

```python
@dataclass
class NormalizedTrial:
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

class TrialNormalizer:
    def normalize(self, raw_trial: dict) -> NormalizedTrial:
        """Convert raw API response to normalized trial structure."""
        
    def _extract_eligibility_criteria(self, criteria_text: str) -> tuple[list[str], list[str]]:
        """Parse eligibility text into inclusion and exclusion lists."""
        
    def _extract_locations(self, locations: list[dict]) -> list[str]:
        """Extract location strings from location objects."""
```

### 3. Semantic Chunker (`chunker.py`)

Splits normalized trials into semantic chunks with metadata.

```python
@dataclass
class TrialChunk:
    chunk_id: str
    nct_id: str
    section_type: Literal["overview", "description", "eligibility", "outcomes"]
    content: str
    metadata: dict  # Contains: nct_id, section_type, phase, status, countries

class SemanticChunker:
    def chunk_trial(self, trial: NormalizedTrial) -> list[TrialChunk]:
        """Split trial into semantic chunks by section."""
        
    def _create_overview_chunk(self, trial: NormalizedTrial) -> TrialChunk:
        """Create overview chunk with title, phase, status, summary."""
        
    def _create_description_chunk(self, trial: NormalizedTrial) -> TrialChunk:
        """Create detailed description chunk."""
        
    def _create_eligibility_chunk(self, trial: NormalizedTrial) -> TrialChunk:
        """Create eligibility criteria chunk."""
        
    def _create_outcomes_chunk(self, trial: NormalizedTrial) -> TrialChunk:
        """Create outcomes chunk with primary and secondary outcomes."""
```

### 4. Embedding Service (`embedding_service.py`)

Generates vector embeddings for chunks and queries.

```python
class EmbeddingService:
    def __init__(self, model: str = "text-embedding-3-small"):
        """Initialize with OpenAI embedding model."""
        
    def embed_text(self, text: str) -> list[float]:
        """Generate embedding for a single text."""
        
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts efficiently."""
```

### 5. Vector Store (`vector_store.py`)

Manages storage and retrieval of embedded chunks using ChromaDB.

```python
@dataclass
class SearchResult:
    chunk: TrialChunk
    score: float

class VectorStore:
    def __init__(self, collection_name: str = "clinical_trials"):
        """Initialize ChromaDB collection."""
        
    def add_chunks(self, chunks: list[TrialChunk], embeddings: list[list[float]]) -> None:
        """Add chunks with embeddings to the store."""
        
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        metadata_filter: dict | None = None
    ) -> list[SearchResult]:
        """Search for similar chunks with optional metadata filtering."""
        
    def upsert_chunks(self, chunks: list[TrialChunk], embeddings: list[list[float]]) -> None:
        """Update existing chunks or insert new ones based on chunk_id."""
        
    def delete_by_nct_id(self, nct_id: str) -> None:
        """Delete all chunks for a specific trial."""
```

### 6. Intent Detector (`intent_detector.py`)

Analyzes user queries to determine appropriate metadata filters.

```python
class QueryIntent(Enum):
    ELIGIBILITY = "eligibility"
    OUTCOMES = "outcomes"
    GENERAL = "general"
    DESCRIPTION = "description"

class IntentDetector:
    def detect_intent(self, query: str) -> QueryIntent:
        """Detect query intent using keyword matching and patterns."""
        
    def build_metadata_filter(self, intent: QueryIntent) -> dict | None:
        """Build ChromaDB metadata filter based on detected intent."""
```

### 7. Query Engine (`query_engine.py`)

Orchestrates the RAG pipeline from query to response.

```python
@dataclass
class QueryResponse:
    answer: str
    citations: list[Citation]
    
@dataclass
class Citation:
    nct_id: str
    title: str
    section_type: str

class QueryEngine:
    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        intent_detector: IntentDetector,
        llm_model: str = "gpt-4o-mini"
    ):
        """Initialize query engine with dependencies."""
        
    def process_query(self, question: str) -> QueryResponse:
        """Process user question and return response with citations."""
        
    def _is_in_scope(self, question: str, retrieved_chunks: list[SearchResult]) -> bool:
        """Check if question is within scope of indexed data."""
        
    def _build_prompt(self, question: str, chunks: list[SearchResult]) -> str:
        """Construct prompt with question and retrieved context."""
        
    def _extract_citations(self, chunks: list[SearchResult]) -> list[Citation]:
        """Extract citation information from retrieved chunks."""
```

### 8. Data Refresh Service (`refresh_service.py`)

Handles incremental updates to the vector store.

```python
class RefreshService:
    def __init__(
        self,
        fetcher: TrialFetcher,
        normalizer: TrialNormalizer,
        chunker: SemanticChunker,
        embedding_service: EmbeddingService,
        vector_store: VectorStore
    ):
        """Initialize refresh service with dependencies."""
        
    def refresh(self) -> RefreshResult:
        """Fetch latest trials and update vector store."""
        
    def _identify_changes(
        self,
        new_trials: list[NormalizedTrial],
        existing_ids: set[str]
    ) -> tuple[list[NormalizedTrial], list[NormalizedTrial]]:
        """Identify new trials and trials needing updates."""
```

### 9. Conversation Interface (`app.py`)

Streamlit-based UI for user interaction.

```python
# Streamlit app structure
def main():
    """Main Streamlit application."""
    
def render_response(response: QueryResponse):
    """Render response with citations in Streamlit."""
    
def render_citations(citations: list[Citation]):
    """Render citation list with NCT IDs and titles."""
```

## Data Models

ClinicalTrials.gov API Documentation can be found in https://clinicaltrials.gov/data-api/api
### ClinicalTrials.gov API Response Structure

The API returns trials in JSON format. Key fields we extract:

```json
{
  "protocolSection": {
    "identificationModule": {
      "nctId": "NCT12345678",
      "briefTitle": "Study Title"
    },
    "statusModule": {
      "overallStatus": "Recruiting",
      "startDateStruct": {"date": "2020-01-15"}
    },
    "descriptionModule": {
      "briefSummary": "...",
      "detailedDescription": "..."
    },
    "eligibilityModule": {
      "eligibilityCriteria": "Inclusion Criteria:\n- ...\nExclusion Criteria:\n- ..."
    },
    "outcomesModule": {
      "primaryOutcomes": [...],
      "secondaryOutcomes": [...]
    },
    "contactsLocationsModule": {
      "locations": [...]
    },
    "sponsorCollaboratorsModule": {
      "leadSponsor": {"name": "..."}
    },
    "armsInterventionsModule": {
      "interventions": [...]
    },
    "designModule": {
      "studyType": "Interventional",
      "phases": ["Phase 2"]
    }
  }
}
```

### ChromaDB Document Schema

```python
# Document stored in ChromaDB
{
    "id": "NCT12345678_overview",  # chunk_id
    "document": "Trial: NCT12345678\nTitle: ...\nPhase: Phase 2\n...",  # chunk content
    "embedding": [0.1, 0.2, ...],  # vector embedding
    "metadata": {
        "nct_id": "NCT12345678",
        "section_type": "overview",
        "phase": "Phase 2",
        "status": "Recruiting",
        "countries": ["France"]
    }
}
```

### Internal Data Models

```python
# Normalized trial representation
NormalizedTrial:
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

# Chunk representation
TrialChunk:
    chunk_id: str  # Format: "{nct_id}_{section_type}"
    nct_id: str
    section_type: "overview" | "description" | "eligibility" | "outcomes"
    content: str
    metadata: dict

# Query response
QueryResponse:
    answer: str
    citations: list[Citation]

Citation:
    nct_id: str
    title: str
    section_type: str
```



## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: API Query Parameter Construction

*For any* fetch configuration with condition and start date range filters (and optional location filter), the constructed API URL SHALL contain query parameters that correctly encode all filter criteria.

**Validates: Requirements 1.1, 6.1**

### Property 2: Field Extraction Completeness

*For any* valid ClinicalTrials.gov API response containing a trial, the normalizer SHALL extract all required fields (NCT ID, title, brief summary, detailed description, eligibility criteria, study status, start date, completion date, sponsor, intervention details, and study locations) with no fields missing or null when present in the source.

**Validates: Requirements 1.2**

### Property 3: Pagination Exhaustion

*For any* sequence of paginated API responses where each response contains a next page token until the final page, the fetcher SHALL retrieve all pages and return the union of all trials from all pages.

**Validates: Requirements 1.3**

### Property 4: Retry with Exponential Backoff

*For any* sequence of N consecutive API failures (where N ≤ 3) followed by a success, the fetcher SHALL retry exactly N times with delays following exponential backoff (delay = base_delay * 2^attempt), and return the successful result.

**Validates: Requirements 1.4**

### Property 5: Normalization Completeness

*For any* raw trial data, the normalized output SHALL contain all specified fields (Trial ID, Title, Study Type, Phase, Recruitment Status, Age Range, Locations, Brief Summary, Detailed Description, Eligibility Criteria with Inclusion/Exclusion separated, Primary Outcomes, and Secondary Outcomes) in a clean narrative format.

**Validates: Requirements 2.1**

### Property 6: Chunking Structure and Metadata Attachment

*For any* normalized trial, the chunker SHALL produce exactly 4 chunks (overview, description, eligibility, outcomes), and each chunk SHALL have metadata containing: nct_id matching the trial, section_type matching the chunk type, countries, phase, and recruitment status.

**Validates: Requirements 2.2, 2.3**

### Property 7: Embedding Dimensionality Consistency

*For any* text input to the embedding service, the generated embedding SHALL be a vector of consistent dimensionality (1536 for text-embedding-3-small) with all values being valid floating-point numbers.

**Validates: Requirements 2.4**

### Property 8: Storage Round-Trip

*For any* chunk with its embedding, storing the chunk in the vector store and then retrieving it by chunk_id SHALL return the identical content and metadata.

**Validates: Requirements 2.5**

### Property 9: Similarity Search Ordering and Limit

*For any* query embedding and parameter K, similarity search SHALL return at most K results, and the results SHALL be ordered by descending similarity score (most similar first).

**Validates: Requirements 2.6, 3.3**

### Property 10: Metadata Filter Correctness

*For any* search with a metadata filter specifying section_type, phase, or status, ALL returned chunks SHALL have metadata values matching the filter criteria.

**Validates: Requirements 2.7**

### Property 11: Idempotent Upsert

*For any* trial, upserting the trial's chunks twice (with or without modifications between upserts) SHALL result in exactly one set of chunks for that trial in the store, with the content reflecting the most recent upsert.

**Validates: Requirements 2.8, 6.2, 6.3**

### Property 12: Intent Detection and Filter Mapping

*For any* query containing eligibility-related keywords (e.g., "eligible", "criteria", "inclusion", "exclusion", "qualify"), the intent detector SHALL return ELIGIBILITY intent and the corresponding metadata filter SHALL specify section_type="eligibility". Similarly for outcomes-related keywords mapping to OUTCOMES intent.

**Validates: Requirements 3.2**

### Property 13: Prompt Construction Completeness

*For any* user question and set of retrieved chunks, the constructed prompt SHALL contain the original question verbatim and the content of all retrieved chunks with their NCT IDs and section types.

**Validates: Requirements 3.4**

### Property 14: Citation Completeness

*For any* query response generated from a set of retrieved chunks, the citations list SHALL contain an entry for each unique NCT ID from the retrieved chunks, with the correct trial title and section types.

**Validates: Requirements 3.6**

### Property 15: Out-of-Scope Detection

*For any* query that does not relate to Alzheimer's clinical trials (e.g., queries about other diseases, non-medical topics), when combined with low retrieval similarity scores, the query engine SHALL return a response indicating the question is outside scope rather than attempting to answer.

**Validates: Requirements 5.1**

## Error Handling

### API Errors (Data Ingestion)

| Error Type | Handling Strategy |
|------------|-------------------|
| Network timeout | Retry with exponential backoff (max 3 retries) |
| HTTP 429 (Rate limit) | Retry with exponential backoff, respect Retry-After header |
| HTTP 5xx (Server error) | Retry with exponential backoff |
| HTTP 4xx (Client error) | Log error, skip trial, continue with next |
| Invalid JSON response | Log error, skip trial, continue with next |
| All retries exhausted | Log error with timestamp and details, raise exception |

### Embedding Service Errors

| Error Type | Handling Strategy |
|------------|-------------------|
| API rate limit | Implement batching with delays between batches |
| Invalid input (empty text) | Skip chunk, log warning |
| API unavailable | Retry with backoff, fail ingestion if persistent |

### Vector Store Errors

| Error Type | Handling Strategy |
|------------|-------------------|
| Collection not found | Create collection automatically |
| Duplicate ID on insert | Use upsert instead of insert |
| Search with invalid filter | Log error, fall back to unfiltered search |

### Query Processing Errors

| Error Type | Handling Strategy |
|------------|-------------------|
| Empty query | Return error message asking for a question |
| LLM API error | Return user-friendly error, log details |
| No results found | Return message suggesting query refinement |
| LLM timeout | Return timeout message, suggest retry |

### Error Response Format

```python
@dataclass
class ErrorResponse:
    error_type: str
    user_message: str
    technical_details: str | None  # Only logged, not shown to user
```

## Testing Strategy

### Testing Approach

This system uses a dual testing approach combining unit tests for specific examples and edge cases with property-based tests for comprehensive input coverage.

### Property-Based Testing Configuration

- **Library**: Hypothesis (Python property-based testing library)
- **Minimum iterations**: 100 per property test
- **Tag format**: `# Feature: clinical-trials-rag-assistant, Property {number}: {property_text}`

Each correctness property from the design document SHALL be implemented as a single property-based test.

### Unit Tests

Unit tests focus on:
- Specific examples demonstrating correct behavior
- Edge cases (empty inputs, malformed data, boundary conditions)
- Error conditions and exception handling
- Integration points between components

### Test Categories

#### 1. Data Ingestion Tests

**Property Tests:**
- Property 1: API query parameter construction
- Property 2: Field extraction completeness
- Property 3: Pagination exhaustion
- Property 4: Retry with exponential backoff

**Unit Tests:**
- Empty API response handling
- Malformed trial data handling
- Missing optional fields handling
- API error response parsing

#### 2. Normalization and Chunking Tests

**Property Tests:**
- Property 5: Normalization completeness
- Property 6: Chunking structure and metadata attachment
- Property 7: Embedding dimensionality consistency

**Unit Tests:**
- Eligibility criteria parsing (various formats)
- Trials with missing optional sections
- Unicode and special character handling
- Very long text truncation

#### 3. Vector Store Tests

**Property Tests:**
- Property 8: Storage round-trip
- Property 9: Similarity search ordering and limit
- Property 10: Metadata filter correctness
- Property 11: Idempotent upsert

**Unit Tests:**
- Empty collection search
- Search with no matching filters
- Concurrent upsert handling

#### 4. Query Processing Tests

**Property Tests:**
- Property 12: Intent detection and filter mapping
- Property 13: Prompt construction completeness
- Property 14: Citation completeness
- Property 15: Out-of-scope detection

**Unit Tests:**
- Ambiguous intent queries
- Queries with multiple intents
- Empty retrieval results
- Very long queries

### Test Data Generation

For property-based tests, use Hypothesis strategies to generate:

```python
# Example strategies
from hypothesis import strategies as st

# Generate valid NCT IDs
nct_id_strategy = st.from_regex(r"NCT[0-9]{8}", fullmatch=True)

# Generate trial phases
phase_strategy = st.sampled_from([None, "Phase 1", "Phase 2", "Phase 3", "Phase 4", "Early Phase 1"])

# Generate recruitment statuses
status_strategy = st.sampled_from(["Recruiting", "Completed", "Active, not recruiting", "Terminated", "Withdrawn"])

# Generate normalized trials
normalized_trial_strategy = st.builds(
    NormalizedTrial,
    nct_id=nct_id_strategy,
    title=st.text(min_size=1, max_size=200),
    # ... other fields
)
```

### Mocking Strategy

- **ClinicalTrials.gov API**: Mock with `responses` library for deterministic testing
- **OpenAI Embedding API**: Mock with fixed embeddings for unit tests, use real API for integration tests
- **OpenAI LLM API**: Mock for unit tests, use real API for end-to-end tests
- **ChromaDB**: Use in-memory collection for tests

### Test Coverage Requirements

- All correctness properties must have corresponding property tests
- Edge cases identified in prework must have unit tests
- Error handling paths must have unit tests
- Minimum 80% code coverage target
