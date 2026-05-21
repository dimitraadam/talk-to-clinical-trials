"""Unit tests for VectorStore class."""

import uuid
import pytest
import chromadb
from chromadb.config import Settings

from src.vector_store import VectorStore
from src.models import TrialChunk


@pytest.fixture
def in_memory_client():
    """Create an in-memory ChromaDB client for testing."""
    return chromadb.Client(Settings(anonymized_telemetry=False))


@pytest.fixture
def vector_store(in_memory_client):
    """Create a VectorStore with in-memory ChromaDB and unique collection name."""
    # Use unique collection name to avoid conflicts between tests
    collection_name = f"test_collection_{uuid.uuid4().hex[:8]}"
    return VectorStore(collection_name=collection_name, client=in_memory_client)


@pytest.fixture
def sample_chunks():
    """Create sample trial chunks for testing."""
    return [
        TrialChunk(
            chunk_id="NCT00000001_overview",
            nct_id="NCT00000001",
            section_type="overview",
            content="Trial NCT00000001: Alzheimer's study in France. Phase 2. Recruiting.",
            metadata={
                "nct_id": "NCT00000001",
                "section_type": "overview",
                "phase": "Phase 2",
                "status": "Recruiting",
                "countries": ["France"],
            },
        ),
        TrialChunk(
            chunk_id="NCT00000001_eligibility",
            nct_id="NCT00000001",
            section_type="eligibility",
            content="Inclusion: Adults 50-80 years. Exclusion: Severe cardiac disease.",
            metadata={
                "nct_id": "NCT00000001",
                "section_type": "eligibility",
                "phase": "Phase 2",
                "status": "Recruiting",
                "countries": ["France"],
            },
        ),
        TrialChunk(
            chunk_id="NCT00000002_overview",
            nct_id="NCT00000002",
            section_type="overview",
            content="Trial NCT00000002: Dementia prevention study. Phase 3. Completed.",
            metadata={
                "nct_id": "NCT00000002",
                "section_type": "overview",
                "phase": "Phase 3",
                "status": "Completed",
                "countries": ["France"],
            },
        ),
    ]


@pytest.fixture
def sample_embeddings():
    """Create sample embeddings (1536 dimensions for text-embedding-3-small)."""
    # Create distinct embeddings for each chunk
    return [
        [0.1] * 1536,  # NCT00000001_overview
        [0.2] * 1536,  # NCT00000001_eligibility
        [0.3] * 1536,  # NCT00000002_overview
    ]


class TestVectorStoreInit:
    """Tests for VectorStore initialization."""

    def test_init_creates_collection(self, in_memory_client):
        """Test that initialization creates a ChromaDB collection."""
        store = VectorStore(collection_name="test_init", client=in_memory_client)
        assert store.count() == 0

    def test_init_with_default_collection_name(self, in_memory_client):
        """Test initialization with default collection name."""
        store = VectorStore(client=in_memory_client)
        assert store.count() == 0


class TestAddChunks:
    """Tests for add_chunks method."""

    def test_add_chunks_stores_data(self, vector_store, sample_chunks, sample_embeddings):
        """Test that add_chunks stores chunks correctly."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        assert vector_store.count() == 3

    def test_add_chunks_empty_list(self, vector_store):
        """Test that add_chunks handles empty list gracefully."""
        vector_store.add_chunks([], [])
        assert vector_store.count() == 0

    def test_add_chunks_preserves_content(self, vector_store, sample_chunks, sample_embeddings):
        """Test that chunk content is preserved after storage."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        retrieved = vector_store.get_by_chunk_id("NCT00000001_overview")
        assert retrieved is not None
        assert retrieved.content == sample_chunks[0].content
        assert retrieved.nct_id == "NCT00000001"
        assert retrieved.section_type == "overview"

    def test_add_chunks_preserves_metadata(self, vector_store, sample_chunks, sample_embeddings):
        """Test that chunk metadata is preserved after storage."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        retrieved = vector_store.get_by_chunk_id("NCT00000001_overview")
        assert retrieved is not None
        assert retrieved.metadata["phase"] == "Phase 2"
        assert retrieved.metadata["status"] == "Recruiting"


class TestSearch:
    """Tests for search method."""

    def test_search_returns_results(self, vector_store, sample_chunks, sample_embeddings):
        """Test that search returns matching results."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        # Search with embedding similar to first chunk
        query_embedding = [0.1] * 1536
        results = vector_store.search(query_embedding, top_k=5)
        
        assert len(results) > 0
        assert all(hasattr(r, 'chunk') and hasattr(r, 'score') for r in results)

    def test_search_respects_top_k(self, vector_store, sample_chunks, sample_embeddings):
        """Test that search respects top_k limit."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        query_embedding = [0.15] * 1536
        results = vector_store.search(query_embedding, top_k=2)
        
        assert len(results) <= 2

    def test_search_orders_by_similarity(self, vector_store, sample_chunks, sample_embeddings):
        """Test that results are ordered by descending similarity score."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        query_embedding = [0.15] * 1536
        results = vector_store.search(query_embedding, top_k=5)
        
        scores = [r.score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_with_section_type_filter(self, vector_store, sample_chunks, sample_embeddings):
        """Test search with section_type metadata filter."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        query_embedding = [0.15] * 1536
        results = vector_store.search(
            query_embedding,
            top_k=5,
            metadata_filter={"section_type": "eligibility"}
        )
        
        assert len(results) == 1
        assert results[0].chunk.section_type == "eligibility"

    def test_search_with_phase_filter(self, vector_store, sample_chunks, sample_embeddings):
        """Test search with phase metadata filter."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        query_embedding = [0.15] * 1536
        results = vector_store.search(
            query_embedding,
            top_k=5,
            metadata_filter={"phase": "Phase 3"}
        )
        
        assert len(results) == 1
        assert results[0].chunk.metadata["phase"] == "Phase 3"

    def test_search_with_status_filter(self, vector_store, sample_chunks, sample_embeddings):
        """Test search with status metadata filter."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        query_embedding = [0.15] * 1536
        results = vector_store.search(
            query_embedding,
            top_k=5,
            metadata_filter={"status": "Recruiting"}
        )
        
        assert len(results) == 2
        assert all(r.chunk.metadata["status"] == "Recruiting" for r in results)

    def test_search_with_multiple_filters(self, vector_store, sample_chunks, sample_embeddings):
        """Test search with multiple metadata filters."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        query_embedding = [0.15] * 1536
        results = vector_store.search(
            query_embedding,
            top_k=5,
            metadata_filter={"section_type": "overview", "status": "Recruiting"}
        )
        
        assert len(results) == 1
        assert results[0].chunk.section_type == "overview"
        assert results[0].chunk.metadata["status"] == "Recruiting"

    def test_search_empty_collection(self, vector_store):
        """Test search on empty collection returns empty list."""
        query_embedding = [0.1] * 1536
        results = vector_store.search(query_embedding, top_k=5)
        
        assert results == []

    def test_search_no_matching_filter(self, vector_store, sample_chunks, sample_embeddings):
        """Test search with filter that matches nothing."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        query_embedding = [0.15] * 1536
        results = vector_store.search(
            query_embedding,
            top_k=5,
            metadata_filter={"phase": "Phase 4"}
        )
        
        assert results == []


class TestUpsertChunks:
    """Tests for upsert_chunks method."""

    def test_upsert_inserts_new_chunks(self, vector_store, sample_chunks, sample_embeddings):
        """Test that upsert inserts new chunks."""
        vector_store.upsert_chunks(sample_chunks, sample_embeddings)
        assert vector_store.count() == 3

    def test_upsert_updates_existing_chunks(self, vector_store, sample_chunks, sample_embeddings):
        """Test that upsert updates existing chunks."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        # Update the first chunk with new content
        updated_chunk = TrialChunk(
            chunk_id="NCT00000001_overview",
            nct_id="NCT00000001",
            section_type="overview",
            content="Updated content for NCT00000001",
            metadata={
                "nct_id": "NCT00000001",
                "section_type": "overview",
                "phase": "Phase 2",
                "status": "Completed",  # Changed status
                "countries": ["France"],
            },
        )
        
        vector_store.upsert_chunks([updated_chunk], [[0.5] * 1536])
        
        # Should still have 3 chunks (no duplicates)
        assert vector_store.count() == 3
        
        # Content should be updated
        retrieved = vector_store.get_by_chunk_id("NCT00000001_overview")
        assert retrieved.content == "Updated content for NCT00000001"
        assert retrieved.metadata["status"] == "Completed"

    def test_upsert_empty_list(self, vector_store):
        """Test that upsert handles empty list gracefully."""
        vector_store.upsert_chunks([], [])
        assert vector_store.count() == 0

    def test_upsert_idempotent(self, vector_store, sample_chunks, sample_embeddings):
        """Test that upserting same chunks twice is idempotent."""
        vector_store.upsert_chunks(sample_chunks, sample_embeddings)
        vector_store.upsert_chunks(sample_chunks, sample_embeddings)
        
        assert vector_store.count() == 3


class TestDeleteByNctId:
    """Tests for delete_by_nct_id method."""

    def test_delete_removes_all_trial_chunks(self, vector_store, sample_chunks, sample_embeddings):
        """Test that delete removes all chunks for a trial."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        assert vector_store.count() == 3
        
        vector_store.delete_by_nct_id("NCT00000001")
        
        # Should have removed 2 chunks (overview and eligibility for NCT00000001)
        assert vector_store.count() == 1
        
        # Remaining chunk should be from NCT00000002
        remaining = vector_store.get_by_chunk_id("NCT00000002_overview")
        assert remaining is not None

    def test_delete_nonexistent_nct_id(self, vector_store, sample_chunks, sample_embeddings):
        """Test that deleting nonexistent NCT ID doesn't affect store."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        vector_store.delete_by_nct_id("NCT99999999")
        
        assert vector_store.count() == 3

    def test_delete_from_empty_store(self, vector_store):
        """Test that delete on empty store doesn't raise error."""
        vector_store.delete_by_nct_id("NCT00000001")
        assert vector_store.count() == 0


class TestGetByChunkId:
    """Tests for get_by_chunk_id method."""

    def test_get_existing_chunk(self, vector_store, sample_chunks, sample_embeddings):
        """Test retrieving an existing chunk by ID."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        chunk = vector_store.get_by_chunk_id("NCT00000001_overview")
        
        assert chunk is not None
        assert chunk.chunk_id == "NCT00000001_overview"
        assert chunk.nct_id == "NCT00000001"

    def test_get_nonexistent_chunk(self, vector_store, sample_chunks, sample_embeddings):
        """Test retrieving a nonexistent chunk returns None."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        
        chunk = vector_store.get_by_chunk_id("nonexistent_id")
        
        assert chunk is None


class TestCount:
    """Tests for count method."""

    def test_count_empty_store(self, vector_store):
        """Test count on empty store returns 0."""
        assert vector_store.count() == 0

    def test_count_after_add(self, vector_store, sample_chunks, sample_embeddings):
        """Test count after adding chunks."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        assert vector_store.count() == 3

    def test_count_after_delete(self, vector_store, sample_chunks, sample_embeddings):
        """Test count after deleting chunks."""
        vector_store.add_chunks(sample_chunks, sample_embeddings)
        vector_store.delete_by_nct_id("NCT00000001")
        assert vector_store.count() == 1
