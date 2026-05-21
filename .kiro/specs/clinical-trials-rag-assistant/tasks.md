# Implementation Plan: Clinical Trials RAG Assistant

## Overview

This plan implements a RAG system for exploring Alzheimer's clinical trials from ClinicalTrials.gov. The implementation follows a bottom-up approach: data models first, then ingestion pipeline, vector storage, query processing, and finally the UI layer.

## Tasks

- [x] 1. Set up project structure and dependencies
  - Create directory structure: `src/`, `tests/`, `tests/property/`
  - Create `requirements.txt` with dependencies: langchain, chromadb, openai, streamlit, httpx, hypothesis, pytest
  - Create `src/__init__.py` and `src/models.py` with data classes: `FetchConfig`, `NormalizedTrial`, `TrialChunk`, `SearchResult`, `QueryResponse`, `Citation`
  - _Requirements: 2.1, 2.2, 2.3_

- [x] 2. Implement Trial Fetcher
  - [x] 2.1 Create `src/trial_fetcher.py` with `TrialFetcher` class
    - Implement `fetch_all_trials()` with pagination handling
    - Implement `_fetch_page()` for single page retrieval
    - Implement `_retry_with_backoff()` for exponential backoff retry logic
    - Construct API URL with query parameters for condition, location, age range, and start date filters
    - _Requirements: 1.1, 1.3, 1.4, 1.5_

  - [ ]* 2.2 Write property test for API query parameter construction
    - **Property 1: API Query Parameter Construction**
    - **Validates: Requirements 1.1, 6.1**

  - [ ]* 2.3 Write property test for pagination exhaustion
    - **Property 3: Pagination Exhaustion**
    - **Validates: Requirements 1.3**

  - [ ]* 2.4 Write property test for retry with exponential backoff
    - **Property 4: Retry with Exponential Backoff**
    - **Validates: Requirements 1.4**

- [x] 3. Implement Data Normalizer
  - [x] 3.1 Create `src/normalizer.py` with `TrialNormalizer` class
    - Implement `normalize()` to convert raw API response to `NormalizedTrial`
    - Implement `_extract_eligibility_criteria()` to parse inclusion/exclusion lists
    - Implement `_extract_locations()` to extract location strings
    - Extract all required fields: NCT ID, title, brief summary, detailed description, eligibility criteria, study status, start date, completion date, sponsor, intervention details, study locations
    - _Requirements: 1.2, 2.1_

  - [ ]* 3.2 Write property test for field extraction completeness
    - **Property 2: Field Extraction Completeness**
    - **Validates: Requirements 1.2**

  - [ ]* 3.3 Write property test for normalization completeness
    - **Property 5: Normalization Completeness**
    - **Validates: Requirements 2.1**

- [x] 4. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Implement Semantic Chunker
  - [x] 5.1 Create `src/chunker.py` with `SemanticChunker` class
    - Implement `chunk_trial()` to split trial into 4 semantic chunks
    - Implement `_create_overview_chunk()` with title, phase, status, summary
    - Implement `_create_description_chunk()` with detailed description
    - Implement `_create_eligibility_chunk()` with inclusion/exclusion criteria
    - Implement `_create_outcomes_chunk()` with primary/secondary outcomes
    - Attach metadata to each chunk: nct_id, section_type, countries, phase, recruitment status
    - _Requirements: 2.2, 2.3_

  - [ ]* 5.2 Write property test for chunking structure and metadata attachment
    - **Property 6: Chunking Structure and Metadata Attachment**
    - **Validates: Requirements 2.2, 2.3**

- [x] 6. Implement Embedding Service
  - [x] 6.1 Create `src/embedding_service.py` with `EmbeddingService` class
    - Implement `__init__()` with OpenAI client initialization (model: text-embedding-3-small)
    - Implement `embed_text()` for single text embedding
    - Implement `embed_batch()` for batch embedding with rate limiting
    - _Requirements: 2.4_

  - [ ]* 6.2 Write property test for embedding dimensionality consistency
    - **Property 7: Embedding Dimensionality Consistency**
    - **Validates: Requirements 2.4**

- [x] 7. Implement Vector Store
  - [x] 7.1 Create `src/vector_store.py` with `VectorStore` class
    - Implement `__init__()` with ChromaDB collection initialization
    - Implement `add_chunks()` to store chunks with embeddings
    - Implement `search()` with similarity search and metadata filtering
    - Implement `upsert_chunks()` for idempotent updates
    - Implement `delete_by_nct_id()` to remove trial chunks
    - _Requirements: 2.5, 2.6, 2.7, 2.8_

  - [ ]* 7.2 Write property test for storage round-trip
    - **Property 8: Storage Round-Trip**
    - **Validates: Requirements 2.5**

  - [ ]* 7.3 Write property test for similarity search ordering and limit
    - **Property 9: Similarity Search Ordering and Limit**
    - **Validates: Requirements 2.6, 3.3**

  - [ ]* 7.4 Write property test for metadata filter correctness
    - **Property 10: Metadata Filter Correctness**
    - **Validates: Requirements 2.7**

  - [ ]* 7.5 Write property test for idempotent upsert
    - **Property 11: Idempotent Upsert**
    - **Validates: Requirements 2.8, 6.2, 6.3**

- [x] 8. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 9. Implement Intent Detector
  - [x] 9.1 Create `src/intent_detector.py` with `IntentDetector` class
    - Define `QueryIntent` enum: ELIGIBILITY, OUTCOMES, GENERAL, DESCRIPTION
    - Implement `detect_intent()` using keyword matching and patterns
    - Implement `build_metadata_filter()` to construct ChromaDB filters based on intent
    - _Requirements: 3.2_

  - [ ]* 9.2 Write property test for intent detection and filter mapping
    - **Property 12: Intent Detection and Filter Mapping**
    - **Validates: Requirements 3.2**

- [x] 10. Implement Query Engine
  - [x] 10.1 Create `src/query_engine.py` with `QueryEngine` class
    - Implement `__init__()` with dependency injection for embedding service, vector store, intent detector
    - Implement `process_query()` to orchestrate RAG pipeline
    - Implement `_is_in_scope()` to detect out-of-scope queries
    - Implement `_build_prompt()` to construct prompt with question and retrieved context
    - Implement `_extract_citations()` to extract NCT IDs and section types from chunks
    - Handle no results found case with user-friendly message
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 5.1, 5.2, 5.3_

  - [ ]* 10.2 Write property test for prompt construction completeness
    - **Property 13: Prompt Construction Completeness**
    - **Validates: Requirements 3.4**

  - [ ]* 10.3 Write property test for citation completeness
    - **Property 14: Citation Completeness**
    - **Validates: Requirements 3.6**

  - [ ]* 10.4 Write property test for out-of-scope detection
    - **Property 15: Out-of-Scope Detection**
    - **Validates: Requirements 5.1**

- [x] 11. Implement Data Refresh Service
  - [x] 11.1 Create `src/refresh_service.py` with `RefreshService` class
    - Implement `__init__()` with dependency injection for all pipeline components
    - Implement `refresh()` to fetch latest trials and update vector store
    - Implement `_identify_changes()` to detect new and updated trials
    - _Requirements: 6.1, 6.2, 6.3_

- [ ]* 12. Checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 13. Implement Streamlit UI
  - [x] 13.1 Create `src/app.py` with Streamlit application
    - Implement `main()` with session state for conversation history
    - Implement text input for user questions
    - Implement `render_response()` to display answers with citations
    - Implement `render_citations()` to show NCT IDs and trial titles
    - Add loading indicator during query processing
    - Add error handling with user-friendly messages
    - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5_

- [x] 14. Create ingestion script and wire components
  - [x] 14.1 Create `src/ingest.py` script
    - Wire together: TrialFetcher → TrialNormalizer → SemanticChunker → EmbeddingService → VectorStore
    - Add CLI interface for running ingestion
    - Add logging for progress and errors
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5, 2.1, 2.2, 2.3, 2.4, 2.5_

  - [x] 14.2 Create configuration module `src/config.py`
    - Define environment variable loading for API keys
    - Define default configuration values
    - _Requirements: 1.1_

- [x] 15. Final checkpoint - Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Property tests use Hypothesis library with minimum 100 iterations per test
- All property tests should be placed in `tests/property/` directory
- Mock external APIs (ClinicalTrials.gov, OpenAI) in tests using `responses` and `unittest.mock`
- Use in-memory ChromaDB collection for tests
