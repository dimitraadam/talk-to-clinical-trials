"""Unit tests for RefreshService class."""

import pytest
from unittest.mock import Mock, MagicMock, patch

from src.refresh_service import RefreshService, RefreshResult
from src.models import NormalizedTrial, TrialChunk, SearchResult
from src.trial_fetcher import TrialFetcher
from src.normalizer import TrialNormalizer
from src.chunker import SemanticChunker
from src.embedding_service import EmbeddingService
from src.vector_store import VectorStore


@pytest.fixture
def mock_fetcher():
    """Create a mock TrialFetcher."""
    return Mock(spec=TrialFetcher)


@pytest.fixture
def mock_normalizer():
    """Create a mock TrialNormalizer."""
    return Mock(spec=TrialNormalizer)


@pytest.fixture
def mock_chunker():
    """Create a mock SemanticChunker."""
    return Mock(spec=SemanticChunker)


@pytest.fixture
def mock_embedding_service():
    """Create a mock EmbeddingService."""
    return Mock(spec=EmbeddingService)


@pytest.fixture
def mock_vector_store():
    """Create a mock VectorStore."""
    return Mock(spec=VectorStore)


@pytest.fixture
def refresh_service(
    mock_fetcher,
    mock_normalizer,
    mock_chunker,
    mock_embedding_service,
    mock_vector_store,
):
    """Create a RefreshService with mocked dependencies."""
    return RefreshService(
        fetcher=mock_fetcher,
        normalizer=mock_normalizer,
        chunker=mock_chunker,
        embedding_service=mock_embedding_service,
        vector_store=mock_vector_store,
    )


@pytest.fixture
def sample_raw_trial():
    """Create a sample raw trial from API."""
    return {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT00000001",
                "briefTitle": "Test Trial",
            },
            "statusModule": {
                "overallStatus": "Recruiting",
            },
        }
    }


@pytest.fixture
def sample_normalized_trial():
    """Create a sample normalized trial."""
    return NormalizedTrial(
        nct_id="NCT00000001",
        title="Test Trial",
        study_type="Interventional",
        phase="Phase 2",
        recruitment_status="Recruiting",
        age_range="18 Years to 65 Years",
        locations=["Paris, France"],
        brief_summary="A test trial summary.",
        detailed_description="Detailed description of the test trial.",
        inclusion_criteria=["Age 18-65", "Diagnosis of Alzheimer's"],
        exclusion_criteria=["Severe cardiac disease"],
        primary_outcomes=["Cognitive improvement"],
        secondary_outcomes=["Quality of life"],
        sponsor="Test Sponsor",
        start_date="2020-01-01",
        completion_date="2025-01-01",
        interventions=["Drug A"],
    )


@pytest.fixture
def sample_chunks(sample_normalized_trial):
    """Create sample chunks for a trial."""
    return [
        TrialChunk(
            chunk_id=f"{sample_normalized_trial.nct_id}_overview",
            nct_id=sample_normalized_trial.nct_id,
            section_type="overview",
            content="Trial overview content",
            metadata={"nct_id": sample_normalized_trial.nct_id, "section_type": "overview"},
        ),
        TrialChunk(
            chunk_id=f"{sample_normalized_trial.nct_id}_description",
            nct_id=sample_normalized_trial.nct_id,
            section_type="description",
            content="Trial description content",
            metadata={"nct_id": sample_normalized_trial.nct_id, "section_type": "description"},
        ),
        TrialChunk(
            chunk_id=f"{sample_normalized_trial.nct_id}_eligibility",
            nct_id=sample_normalized_trial.nct_id,
            section_type="eligibility",
            content="Trial eligibility content",
            metadata={"nct_id": sample_normalized_trial.nct_id, "section_type": "eligibility"},
        ),
        TrialChunk(
            chunk_id=f"{sample_normalized_trial.nct_id}_outcomes",
            nct_id=sample_normalized_trial.nct_id,
            section_type="outcomes",
            content="Trial outcomes content",
            metadata={"nct_id": sample_normalized_trial.nct_id, "section_type": "outcomes"},
        ),
    ]


class TestRefreshServiceInit:
    """Tests for RefreshService initialization."""

    def test_init_stores_dependencies(
        self,
        mock_fetcher,
        mock_normalizer,
        mock_chunker,
        mock_embedding_service,
        mock_vector_store,
    ):
        """Test that __init__ stores all dependencies."""
        service = RefreshService(
            fetcher=mock_fetcher,
            normalizer=mock_normalizer,
            chunker=mock_chunker,
            embedding_service=mock_embedding_service,
            vector_store=mock_vector_store,
        )
        
        assert service._fetcher is mock_fetcher
        assert service._normalizer is mock_normalizer
        assert service._chunker is mock_chunker
        assert service._embedding_service is mock_embedding_service
        assert service._vector_store is mock_vector_store


class TestRefresh:
    """Tests for refresh method."""

    def test_refresh_with_new_trials(
        self,
        refresh_service,
        mock_fetcher,
        mock_normalizer,
        mock_chunker,
        mock_embedding_service,
        mock_vector_store,
        sample_raw_trial,
        sample_normalized_trial,
        sample_chunks,
    ):
        """Test refresh adds new trials to empty vector store."""
        # Setup mocks
        mock_fetcher.fetch_all_trials.return_value = [sample_raw_trial]
        mock_normalizer.normalize.return_value = sample_normalized_trial
        mock_chunker.chunk_trial.return_value = sample_chunks
        mock_embedding_service.embed_batch.return_value = [[0.1] * 1536] * 4
        mock_vector_store.count.return_value = 0
        mock_vector_store.search.return_value = []
        
        # Execute
        result = refresh_service.refresh()
        
        # Verify
        assert result.new_trials_count == 1
        assert result.updated_trials_count == 0
        assert result.total_trials == 1
        
        mock_fetcher.fetch_all_trials.assert_called_once()
        mock_normalizer.normalize.assert_called_once_with(sample_raw_trial)
        mock_chunker.chunk_trial.assert_called_once_with(sample_normalized_trial)
        mock_embedding_service.embed_batch.assert_called_once()
        mock_vector_store.upsert_chunks.assert_called_once()

    def test_refresh_with_no_changes(
        self,
        refresh_service,
        mock_fetcher,
        mock_normalizer,
        mock_chunker,
        mock_embedding_service,
        mock_vector_store,
        sample_raw_trial,
        sample_normalized_trial,
        sample_chunks,
    ):
        """Test refresh with existing unchanged trials."""
        # Setup mocks - trial already exists with same content
        mock_fetcher.fetch_all_trials.return_value = [sample_raw_trial]
        mock_normalizer.normalize.return_value = sample_normalized_trial
        mock_chunker.chunk_trial.return_value = sample_chunks
        mock_vector_store.count.return_value = 4  # 4 chunks for 1 trial
        
        # Return existing trial in search results
        existing_chunk = TrialChunk(
            chunk_id="NCT00000001_overview",
            nct_id="NCT00000001",
            section_type="overview",
            content="Trial overview content",  # Same content as sample_chunks
            metadata={"nct_id": "NCT00000001", "section_type": "overview"},
        )
        mock_vector_store.search.return_value = [
            SearchResult(chunk=existing_chunk, score=0.5)
        ]
        mock_vector_store.get_by_chunk_id.return_value = existing_chunk
        
        # Execute
        result = refresh_service.refresh()
        
        # Verify - no new or updated trials
        assert result.new_trials_count == 0
        assert result.updated_trials_count == 0
        assert result.total_trials == 1
        
        # upsert_chunks should not be called since no changes
        mock_vector_store.upsert_chunks.assert_not_called()

    def test_refresh_with_updated_trial(
        self,
        refresh_service,
        mock_fetcher,
        mock_normalizer,
        mock_chunker,
        mock_embedding_service,
        mock_vector_store,
        sample_raw_trial,
        sample_normalized_trial,
        sample_chunks,
    ):
        """Test refresh detects and updates changed trials."""
        # Setup mocks - trial exists but with different content
        mock_fetcher.fetch_all_trials.return_value = [sample_raw_trial]
        mock_normalizer.normalize.return_value = sample_normalized_trial
        mock_chunker.chunk_trial.return_value = sample_chunks
        mock_embedding_service.embed_batch.return_value = [[0.1] * 1536] * 4
        mock_vector_store.count.return_value = 4
        
        # Return existing trial with different content
        existing_chunk = TrialChunk(
            chunk_id="NCT00000001_overview",
            nct_id="NCT00000001",
            section_type="overview",
            content="OLD content that is different",  # Different from sample_chunks
            metadata={"nct_id": "NCT00000001", "section_type": "overview"},
        )
        mock_vector_store.search.return_value = [
            SearchResult(chunk=existing_chunk, score=0.5)
        ]
        mock_vector_store.get_by_chunk_id.return_value = existing_chunk
        
        # Execute
        result = refresh_service.refresh()
        
        # Verify - trial should be updated
        assert result.new_trials_count == 0
        assert result.updated_trials_count == 1
        assert result.total_trials == 1
        
        mock_vector_store.upsert_chunks.assert_called_once()

    def test_refresh_with_empty_api_response(
        self,
        refresh_service,
        mock_fetcher,
        mock_vector_store,
    ):
        """Test refresh handles empty API response."""
        mock_fetcher.fetch_all_trials.return_value = []
        mock_vector_store.count.return_value = 0
        mock_vector_store.search.return_value = []
        
        result = refresh_service.refresh()
        
        assert result.new_trials_count == 0
        assert result.updated_trials_count == 0
        assert result.total_trials == 0

    def test_refresh_with_multiple_trials(
        self,
        refresh_service,
        mock_fetcher,
        mock_normalizer,
        mock_chunker,
        mock_embedding_service,
        mock_vector_store,
    ):
        """Test refresh with multiple new trials."""
        # Setup - 3 new trials
        raw_trials = [
            {"protocolSection": {"identificationModule": {"nctId": f"NCT0000000{i}"}}}
            for i in range(1, 4)
        ]
        
        normalized_trials = [
            NormalizedTrial(
                nct_id=f"NCT0000000{i}",
                title=f"Trial {i}",
                study_type="Interventional",
                phase="Phase 2",
                recruitment_status="Recruiting",
                age_range="18 Years to 65 Years",
                locations=["Paris, France"],
                brief_summary=f"Summary {i}",
                detailed_description=f"Description {i}",
                inclusion_criteria=[],
                exclusion_criteria=[],
                primary_outcomes=[],
                secondary_outcomes=[],
                sponsor="Sponsor",
                start_date="2020-01-01",
                completion_date=None,
                interventions=[],
            )
            for i in range(1, 4)
        ]
        
        mock_fetcher.fetch_all_trials.return_value = raw_trials
        mock_normalizer.normalize.side_effect = normalized_trials
        mock_chunker.chunk_trial.return_value = [
            TrialChunk(
                chunk_id="test_overview",
                nct_id="test",
                section_type="overview",
                content="content",
                metadata={},
            )
        ]
        mock_embedding_service.embed_batch.return_value = [[0.1] * 1536]
        mock_vector_store.count.return_value = 0
        mock_vector_store.search.return_value = []
        
        result = refresh_service.refresh()
        
        assert result.new_trials_count == 3
        assert result.updated_trials_count == 0
        assert result.total_trials == 3


class TestIdentifyChanges:
    """Tests for _identify_changes method."""

    def test_identify_changes_all_new(
        self,
        refresh_service,
        sample_normalized_trial,
    ):
        """Test _identify_changes with all new trials."""
        new_trials, updated_trials = refresh_service._identify_changes(
            new_trials=[sample_normalized_trial],
            existing_ids=set(),
        )
        
        assert len(new_trials) == 1
        assert len(updated_trials) == 0
        assert new_trials[0].nct_id == sample_normalized_trial.nct_id

    def test_identify_changes_existing_unchanged(
        self,
        refresh_service,
        mock_vector_store,
        mock_chunker,
        sample_normalized_trial,
        sample_chunks,
    ):
        """Test _identify_changes with existing unchanged trial."""
        # Setup - existing chunk with same content
        existing_chunk = sample_chunks[0]  # overview chunk
        mock_vector_store.get_by_chunk_id.return_value = existing_chunk
        mock_chunker.chunk_trial.return_value = sample_chunks
        
        new_trials, updated_trials = refresh_service._identify_changes(
            new_trials=[sample_normalized_trial],
            existing_ids={sample_normalized_trial.nct_id},
        )
        
        assert len(new_trials) == 0
        assert len(updated_trials) == 0

    def test_identify_changes_existing_changed(
        self,
        refresh_service,
        mock_vector_store,
        mock_chunker,
        sample_normalized_trial,
        sample_chunks,
    ):
        """Test _identify_changes with existing changed trial."""
        # Setup - existing chunk with different content
        old_chunk = TrialChunk(
            chunk_id=f"{sample_normalized_trial.nct_id}_overview",
            nct_id=sample_normalized_trial.nct_id,
            section_type="overview",
            content="OLD different content",
            metadata={},
        )
        mock_vector_store.get_by_chunk_id.return_value = old_chunk
        mock_chunker.chunk_trial.return_value = sample_chunks
        
        new_trials, updated_trials = refresh_service._identify_changes(
            new_trials=[sample_normalized_trial],
            existing_ids={sample_normalized_trial.nct_id},
        )
        
        assert len(new_trials) == 0
        assert len(updated_trials) == 1
        assert updated_trials[0].nct_id == sample_normalized_trial.nct_id

    def test_identify_changes_mixed(
        self,
        refresh_service,
        mock_vector_store,
        mock_chunker,
    ):
        """Test _identify_changes with mix of new and existing trials."""
        # Create 3 trials: 1 new, 1 unchanged, 1 changed
        trials = [
            NormalizedTrial(
                nct_id=f"NCT0000000{i}",
                title=f"Trial {i}",
                study_type="Interventional",
                phase="Phase 2",
                recruitment_status="Recruiting",
                age_range="18 Years to 65 Years",
                locations=["Paris, France"],
                brief_summary=f"Summary {i}",
                detailed_description=f"Description {i}",
                inclusion_criteria=[],
                exclusion_criteria=[],
                primary_outcomes=[],
                secondary_outcomes=[],
                sponsor="Sponsor",
                start_date="2020-01-01",
                completion_date=None,
                interventions=[],
            )
            for i in range(1, 4)
        ]
        
        # NCT00000001 is new (not in existing_ids)
        # NCT00000002 exists and is unchanged
        # NCT00000003 exists and is changed
        existing_ids = {"NCT00000002", "NCT00000003"}
        
        def get_chunk_side_effect(chunk_id):
            if chunk_id == "NCT00000002_overview":
                # Return chunk with matching content
                return TrialChunk(
                    chunk_id="NCT00000002_overview",
                    nct_id="NCT00000002",
                    section_type="overview",
                    content="Matching content for NCT00000002",
                    metadata={},
                )
            elif chunk_id == "NCT00000003_overview":
                # Return chunk with different content
                return TrialChunk(
                    chunk_id="NCT00000003_overview",
                    nct_id="NCT00000003",
                    section_type="overview",
                    content="OLD content that differs",
                    metadata={},
                )
            return None
        
        def chunk_trial_side_effect(trial):
            return [
                TrialChunk(
                    chunk_id=f"{trial.nct_id}_overview",
                    nct_id=trial.nct_id,
                    section_type="overview",
                    content=f"Matching content for {trial.nct_id}",
                    metadata={},
                )
            ]
        
        mock_vector_store.get_by_chunk_id.side_effect = get_chunk_side_effect
        mock_chunker.chunk_trial.side_effect = chunk_trial_side_effect
        
        new_trials, updated_trials = refresh_service._identify_changes(
            new_trials=trials,
            existing_ids=existing_ids,
        )
        
        assert len(new_trials) == 1
        assert new_trials[0].nct_id == "NCT00000001"
        assert len(updated_trials) == 1
        assert updated_trials[0].nct_id == "NCT00000003"


class TestHasTrialChanged:
    """Tests for _has_trial_changed method."""

    def test_has_trial_changed_no_stored_chunk(
        self,
        refresh_service,
        mock_vector_store,
        sample_normalized_trial,
    ):
        """Test _has_trial_changed returns True when no stored chunk exists."""
        mock_vector_store.get_by_chunk_id.return_value = None
        
        result = refresh_service._has_trial_changed(sample_normalized_trial)
        
        assert result is True

    def test_has_trial_changed_same_content(
        self,
        refresh_service,
        mock_vector_store,
        mock_chunker,
        sample_normalized_trial,
        sample_chunks,
    ):
        """Test _has_trial_changed returns False when content is same."""
        mock_vector_store.get_by_chunk_id.return_value = sample_chunks[0]
        mock_chunker.chunk_trial.return_value = sample_chunks
        
        result = refresh_service._has_trial_changed(sample_normalized_trial)
        
        assert result is False

    def test_has_trial_changed_different_content(
        self,
        refresh_service,
        mock_vector_store,
        mock_chunker,
        sample_normalized_trial,
        sample_chunks,
    ):
        """Test _has_trial_changed returns True when content differs."""
        old_chunk = TrialChunk(
            chunk_id=f"{sample_normalized_trial.nct_id}_overview",
            nct_id=sample_normalized_trial.nct_id,
            section_type="overview",
            content="Different old content",
            metadata={},
        )
        mock_vector_store.get_by_chunk_id.return_value = old_chunk
        mock_chunker.chunk_trial.return_value = sample_chunks
        
        result = refresh_service._has_trial_changed(sample_normalized_trial)
        
        assert result is True


class TestGetExistingTrialIds:
    """Tests for _get_existing_trial_ids method."""

    def test_get_existing_trial_ids_empty_store(
        self,
        refresh_service,
        mock_vector_store,
    ):
        """Test _get_existing_trial_ids returns empty set for empty store."""
        mock_vector_store.count.return_value = 0
        
        result = refresh_service._get_existing_trial_ids()
        
        assert result == set()

    def test_get_existing_trial_ids_with_trials(
        self,
        refresh_service,
        mock_vector_store,
    ):
        """Test _get_existing_trial_ids returns correct IDs."""
        mock_vector_store.count.return_value = 8  # 2 trials * 4 chunks
        
        # Return search results with 2 different NCT IDs
        mock_vector_store.search.return_value = [
            SearchResult(
                chunk=TrialChunk(
                    chunk_id="NCT00000001_overview",
                    nct_id="NCT00000001",
                    section_type="overview",
                    content="content",
                    metadata={},
                ),
                score=0.5,
            ),
            SearchResult(
                chunk=TrialChunk(
                    chunk_id="NCT00000002_overview",
                    nct_id="NCT00000002",
                    section_type="overview",
                    content="content",
                    metadata={},
                ),
                score=0.4,
            ),
        ]
        
        result = refresh_service._get_existing_trial_ids()
        
        assert result == {"NCT00000001", "NCT00000002"}


class TestProcessTrials:
    """Tests for _process_trials method."""

    def test_process_trials_empty_list(
        self,
        refresh_service,
        mock_chunker,
        mock_embedding_service,
        mock_vector_store,
    ):
        """Test _process_trials handles empty list."""
        refresh_service._process_trials([])
        
        mock_chunker.chunk_trial.assert_not_called()
        mock_embedding_service.embed_batch.assert_not_called()
        mock_vector_store.upsert_chunks.assert_not_called()

    def test_process_trials_single_trial(
        self,
        refresh_service,
        mock_chunker,
        mock_embedding_service,
        mock_vector_store,
        sample_normalized_trial,
        sample_chunks,
    ):
        """Test _process_trials processes single trial correctly."""
        mock_chunker.chunk_trial.return_value = sample_chunks
        mock_embedding_service.embed_batch.return_value = [[0.1] * 1536] * 4
        
        refresh_service._process_trials([sample_normalized_trial])
        
        mock_chunker.chunk_trial.assert_called_once_with(sample_normalized_trial)
        mock_embedding_service.embed_batch.assert_called_once()
        mock_vector_store.upsert_chunks.assert_called_once()
        
        # Verify correct chunks and embeddings were passed
        call_args = mock_vector_store.upsert_chunks.call_args
        assert len(call_args[0][0]) == 4  # 4 chunks
        assert len(call_args[0][1]) == 4  # 4 embeddings

    def test_process_trials_multiple_trials(
        self,
        refresh_service,
        mock_chunker,
        mock_embedding_service,
        mock_vector_store,
    ):
        """Test _process_trials processes multiple trials."""
        trials = [
            NormalizedTrial(
                nct_id=f"NCT0000000{i}",
                title=f"Trial {i}",
                study_type="Interventional",
                phase="Phase 2",
                recruitment_status="Recruiting",
                age_range="18 Years to 65 Years",
                locations=["Paris, France"],
                brief_summary=f"Summary {i}",
                detailed_description=f"Description {i}",
                inclusion_criteria=[],
                exclusion_criteria=[],
                primary_outcomes=[],
                secondary_outcomes=[],
                sponsor="Sponsor",
                start_date="2020-01-01",
                completion_date=None,
                interventions=[],
            )
            for i in range(1, 3)
        ]
        
        # Each trial produces 4 chunks
        mock_chunker.chunk_trial.return_value = [
            TrialChunk(
                chunk_id="test",
                nct_id="test",
                section_type="overview",
                content="content",
                metadata={},
            )
        ]
        mock_embedding_service.embed_batch.return_value = [[0.1] * 1536] * 2
        
        refresh_service._process_trials(trials)
        
        assert mock_chunker.chunk_trial.call_count == 2
        mock_embedding_service.embed_batch.assert_called_once()
        mock_vector_store.upsert_chunks.assert_called_once()


class TestRefreshResult:
    """Tests for RefreshResult dataclass."""

    def test_refresh_result_creation(self):
        """Test RefreshResult can be created with all fields."""
        result = RefreshResult(
            new_trials_count=5,
            updated_trials_count=3,
            total_trials=10,
        )
        
        assert result.new_trials_count == 5
        assert result.updated_trials_count == 3
        assert result.total_trials == 10

    def test_refresh_result_zero_values(self):
        """Test RefreshResult with zero values."""
        result = RefreshResult(
            new_trials_count=0,
            updated_trials_count=0,
            total_trials=0,
        )
        
        assert result.new_trials_count == 0
        assert result.updated_trials_count == 0
        assert result.total_trials == 0
