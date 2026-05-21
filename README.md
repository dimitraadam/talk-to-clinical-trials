# Clinical Trials RAG Assistant

A conversational AI assistant that lets users explore clinical trials using natural language queries.

## Business Goal

Users spend significant time manually searching ClinicalTrials.gov to find relevant studies. This assistant enables them to ask questions like "What are common exclusion criteria across trials?", "Find trials in Europe that are recruiting adults", "Which studies measure cognitive outcomes?" and get instant, cited answers.

## MVP Scope

This is an MVP focused on **Alzheimer's clinical trials from 2025-2026**. However, the system is fully configurable—you can ingest trials for any condition, date range, or location by changing environment variables.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        API[ClinicalTrials.gov API]
        Fetcher[Trial Fetcher]
        Normalizer[Normalizer]
        Chunker[Chunker]
        Embedder[Embedding Service]
    end

    subgraph Storage
        VectorDB[(ChromaDB)]
    end

    subgraph Query
        UI[Streamlit UI]
        QueryEngine[Query Engine]
        LLM[Google Gemini]
    end

    User((User))

    API --> Fetcher --> Normalizer --> Chunker --> Embedder --> VectorDB
    User --> UI --> QueryEngine
    QueryEngine --> VectorDB
    QueryEngine --> LLM
    LLM --> UI --> User
```

## Components

### Ingest Pipeline

Fetches trials from ClinicalTrials.gov, normalizes the raw JSON into clean text, splits each trial into semantic chunks (overview, eligibility, outcomes, description), and generates embeddings.

Run with: `python src/ingest.py`

### Vector Store

ChromaDB stores trial chunks with their embeddings and metadata. Supports semantic similarity search with metadata filtering (by section type, phase, status).

### Query Engine

Orchestrates the RAG pipeline: embeds the user question, retrieves relevant chunks, detects query intent to apply filters, builds a prompt with context, and calls the LLM.

### LLM

Google Gemini generates answers grounded in the retrieved trial data. The system prompt instructs it to only use provided context and cite sources.

### UI

Streamlit chat interface where users type questions and receive answers with clickable citations linking to ClinicalTrials.gov.

Run with: `streamlit run src/app.py`

## Quick Start

1. Get a free API key from https://aistudio.google.com
2. Copy `.env.example` to `.env` and add your key
3. Install dependencies: `pip install -r requirements.txt`
4. Ingest trials: `python src/ingest.py`
5. Start the app: `streamlit run src/app.py`

## Configuration

All settings are in `.env`:

| Variable | Description | Default |
|----------|-------------|---------|
| `GOOGLE_API_KEY` | Required. Gemini API key | - |
| `FETCH_CONDITION` | Disease/condition to search | Alzheimer |
| `FETCH_MIN_START_YEAR` | Earliest trial start year | 2025 |
| `FETCH_MAX_START_YEAR` | Latest trial start year | 2026 |
| `FETCH_LOCATION_COUNTRY` | Optional country filter | (none) |
| `LLM_MODEL` | Gemini model for responses | gemini-2.5-flash |
| `EMBEDDING_MODEL` | Gemini model for embeddings | gemini-embedding-001 |
