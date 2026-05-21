"""Unit tests for the SemanticChunker class."""

import pytest

from src.chunker import SemanticChunker
from src.models import NormalizedTrial, TrialChunk


@pytest.fixture
def chunker():
    """Create a SemanticChunker instance."""
    return SemanticChunker()


@pytest.fixture
def sample_trial():
    """Create a sample normalized trial for testing."""
    return NormalizedTrial(
        nct_id="NCT12345678",
        title="Study of Drug X for Alzheimer's Disease",
        study_type="Interventional",
        phase="Phase 2",
        recruitment_status="Recruiting",
        age_range="18 Years to 85 Years",
        locations=[
            "Hospital A, Paris, France",
            "Hospital B, Lyon, France",
            "Hospital C, Berlin, Germany",
        ],
        brief_summary="This study evaluates the efficacy of Drug X in treating Alzheimer's disease.",
        detailed_description="A detailed description of the study methodology and objectives.",
        inclusion_criteria=[
            "Age 18-85 years",
            "Diagnosis of Alzheimer's disease",
            "MMSE score between 10-24",
        ],
        exclusion_criteria=[
            "History of stroke",
            "Current use of cholinesterase inhibitors",
        ],
        primary_outcomes=[
            "Change in ADAS-Cog score from baseline to week 24",
        ],
        secondary_outcomes=[
            "Change in CDR-SB score",
            "Change in ADCS-ADL score",
        ],
        sponsor="Pharma Company Inc.",
        start_date="2023-01-15",
        completion_date="2025-06-30",
        interventions=["Drug X 10mg daily", "Placebo"],
    )


@pytest.fixture
def minimal_trial():
    """Create a minimal trial with empty optional fields."""
    return NormalizedTrial(
        nct_id="NCT00000001",
        title="Minimal Study",
        study_type="Observational",
        phase=None,
        recruitment_status="Completed",
        age_range="Adults",
        locations=[],
        brief_summary="A brief summary.",
        detailed_description="",
        inclusion_criteria=[],
        exclusion_criteria=[],
        primary_outcomes=[],
        secondary_outcomes=[],
        sponsor="Unknown",
        start_date="2020-01-01",
        completion_date=None,
        interventions=[],
    )


class TestChunkTrial:
    """Tests for chunk_trial method."""

    def test_returns_exactly_four_chunks(self, chunker, sample_trial):
        """chunk_trial should return exactly 4 chunks."""
        chunks = chunker.chunk_trial(sample_trial)
        assert len(chunks) == 4

    def test_chunk_section_types(self, chunker, sample_trial):
        """chunk_trial should return chunks with correct section types."""
        chunks = chunker.chunk_trial(sample_trial)
        section_types = [chunk.section_type for chunk in chunks]
        assert section_types == ["overview", "description", "eligibility", "outcomes"]

    def test_all_chunks_have_correct_nct_id(self, chunker, sample_trial):
        """All chunks should have the trial's NCT ID."""
        chunks = chunker.chunk_trial(sample_trial)
        for chunk in chunks:
            assert chunk.nct_id == sample_trial.nct_id

    def test_chunk_ids_follow_format(self, chunker, sample_trial):
        """Chunk IDs should follow the format {nct_id}_{section_type}."""
        chunks = chunker.chunk_trial(sample_trial)
        expected_ids = [
            "NCT12345678_overview",
            "NCT12345678_description",
            "NCT12345678_eligibility",
            "NCT12345678_outcomes",
        ]
        actual_ids = [chunk.chunk_id for chunk in chunks]
        assert actual_ids == expected_ids

    def test_all_chunks_are_trial_chunk_instances(self, chunker, sample_trial):
        """All returned items should be TrialChunk instances."""
        chunks = chunker.chunk_trial(sample_trial)
        for chunk in chunks:
            assert isinstance(chunk, TrialChunk)


class TestOverviewChunk:
    """Tests for _create_overview_chunk method."""

    def test_contains_title(self, chunker, sample_trial):
        """Overview chunk should contain the trial title."""
        chunk = chunker._create_overview_chunk(sample_trial)
        assert sample_trial.title in chunk.content

    def test_contains_phase(self, chunker, sample_trial):
        """Overview chunk should contain the phase."""
        chunk = chunker._create_overview_chunk(sample_trial)
        assert "Phase 2" in chunk.content

    def test_contains_status(self, chunker, sample_trial):
        """Overview chunk should contain the recruitment status."""
        chunk = chunker._create_overview_chunk(sample_trial)
        assert "Recruiting" in chunk.content

    def test_contains_brief_summary(self, chunker, sample_trial):
        """Overview chunk should contain the brief summary."""
        chunk = chunker._create_overview_chunk(sample_trial)
        assert sample_trial.brief_summary in chunk.content

    def test_contains_nct_id(self, chunker, sample_trial):
        """Overview chunk should contain the NCT ID."""
        chunk = chunker._create_overview_chunk(sample_trial)
        assert sample_trial.nct_id in chunk.content

    def test_handles_none_phase(self, chunker, minimal_trial):
        """Overview chunk should handle None phase gracefully."""
        chunk = chunker._create_overview_chunk(minimal_trial)
        assert "Not specified" in chunk.content

    def test_includes_completion_date_when_present(self, chunker, sample_trial):
        """Overview chunk should include completion date when present."""
        chunk = chunker._create_overview_chunk(sample_trial)
        assert "2025-06-30" in chunk.content

    def test_excludes_completion_date_when_none(self, chunker, minimal_trial):
        """Overview chunk should not include completion date line when None."""
        chunk = chunker._create_overview_chunk(minimal_trial)
        assert "Completion Date" not in chunk.content


class TestDescriptionChunk:
    """Tests for _create_description_chunk method."""

    def test_contains_detailed_description(self, chunker, sample_trial):
        """Description chunk should contain the detailed description."""
        chunk = chunker._create_description_chunk(sample_trial)
        assert sample_trial.detailed_description in chunk.content

    def test_contains_interventions(self, chunker, sample_trial):
        """Description chunk should contain interventions."""
        chunk = chunker._create_description_chunk(sample_trial)
        assert "Drug X 10mg daily" in chunk.content
        assert "Placebo" in chunk.content

    def test_handles_empty_description(self, chunker, minimal_trial):
        """Description chunk should handle empty detailed description."""
        chunk = chunker._create_description_chunk(minimal_trial)
        assert "No detailed description available" in chunk.content

    def test_handles_empty_interventions(self, chunker, minimal_trial):
        """Description chunk should handle empty interventions list."""
        chunk = chunker._create_description_chunk(minimal_trial)
        assert "Interventions" not in chunk.content


class TestEligibilityChunk:
    """Tests for _create_eligibility_chunk method."""

    def test_contains_inclusion_criteria(self, chunker, sample_trial):
        """Eligibility chunk should contain inclusion criteria."""
        chunk = chunker._create_eligibility_chunk(sample_trial)
        assert "Age 18-85 years" in chunk.content
        assert "Diagnosis of Alzheimer's disease" in chunk.content

    def test_contains_exclusion_criteria(self, chunker, sample_trial):
        """Eligibility chunk should contain exclusion criteria."""
        chunk = chunker._create_eligibility_chunk(sample_trial)
        assert "History of stroke" in chunk.content
        assert "Current use of cholinesterase inhibitors" in chunk.content

    def test_contains_age_range(self, chunker, sample_trial):
        """Eligibility chunk should contain age range."""
        chunk = chunker._create_eligibility_chunk(sample_trial)
        assert sample_trial.age_range in chunk.content

    def test_handles_empty_inclusion_criteria(self, chunker, minimal_trial):
        """Eligibility chunk should handle empty inclusion criteria."""
        chunk = chunker._create_eligibility_chunk(minimal_trial)
        assert "No inclusion criteria specified" in chunk.content

    def test_handles_empty_exclusion_criteria(self, chunker, minimal_trial):
        """Eligibility chunk should handle empty exclusion criteria."""
        chunk = chunker._create_eligibility_chunk(minimal_trial)
        assert "No exclusion criteria specified" in chunk.content


class TestOutcomesChunk:
    """Tests for _create_outcomes_chunk method."""

    def test_contains_primary_outcomes(self, chunker, sample_trial):
        """Outcomes chunk should contain primary outcomes."""
        chunk = chunker._create_outcomes_chunk(sample_trial)
        assert "Change in ADAS-Cog score from baseline to week 24" in chunk.content

    def test_contains_secondary_outcomes(self, chunker, sample_trial):
        """Outcomes chunk should contain secondary outcomes."""
        chunk = chunker._create_outcomes_chunk(sample_trial)
        assert "Change in CDR-SB score" in chunk.content
        assert "Change in ADCS-ADL score" in chunk.content

    def test_handles_empty_primary_outcomes(self, chunker, minimal_trial):
        """Outcomes chunk should handle empty primary outcomes."""
        chunk = chunker._create_outcomes_chunk(minimal_trial)
        assert "No primary outcomes specified" in chunk.content

    def test_handles_empty_secondary_outcomes(self, chunker, minimal_trial):
        """Outcomes chunk should handle empty secondary outcomes."""
        chunk = chunker._create_outcomes_chunk(minimal_trial)
        assert "No secondary outcomes specified" in chunk.content


class TestMetadata:
    """Tests for metadata attachment."""

    def test_all_chunks_have_required_metadata_keys(self, chunker, sample_trial):
        """All chunks should have required metadata keys."""
        chunks = chunker.chunk_trial(sample_trial)
        required_keys = {"nct_id", "section_type", "phase", "status", "countries"}
        
        for chunk in chunks:
            assert set(chunk.metadata.keys()) == required_keys

    def test_metadata_nct_id_matches_trial(self, chunker, sample_trial):
        """Metadata nct_id should match the trial's NCT ID."""
        chunks = chunker.chunk_trial(sample_trial)
        for chunk in chunks:
            assert chunk.metadata["nct_id"] == sample_trial.nct_id

    def test_metadata_section_type_matches_chunk(self, chunker, sample_trial):
        """Metadata section_type should match the chunk's section_type."""
        chunks = chunker.chunk_trial(sample_trial)
        for chunk in chunks:
            assert chunk.metadata["section_type"] == chunk.section_type

    def test_metadata_phase_matches_trial(self, chunker, sample_trial):
        """Metadata phase should match the trial's phase."""
        chunks = chunker.chunk_trial(sample_trial)
        for chunk in chunks:
            assert chunk.metadata["phase"] == sample_trial.phase

    def test_metadata_status_matches_trial(self, chunker, sample_trial):
        """Metadata status should match the trial's recruitment status."""
        chunks = chunker.chunk_trial(sample_trial)
        for chunk in chunks:
            assert chunk.metadata["status"] == sample_trial.recruitment_status

    def test_metadata_countries_extracted_correctly(self, chunker, sample_trial):
        """Metadata countries should be extracted from locations."""
        chunks = chunker.chunk_trial(sample_trial)
        expected_countries = ["France", "Germany"]
        for chunk in chunks:
            assert chunk.metadata["countries"] == expected_countries

    def test_metadata_handles_none_phase(self, chunker, minimal_trial):
        """Metadata should handle None phase."""
        chunks = chunker.chunk_trial(minimal_trial)
        for chunk in chunks:
            assert chunk.metadata["phase"] is None


class TestExtractCountries:
    """Tests for _extract_countries method."""

    def test_extracts_single_country(self, chunker):
        """Should extract country from single location."""
        locations = ["Hospital A, Paris, France"]
        countries = chunker._extract_countries(locations)
        assert countries == ["France"]

    def test_extracts_multiple_countries(self, chunker):
        """Should extract multiple unique countries."""
        locations = [
            "Hospital A, Paris, France",
            "Hospital B, Berlin, Germany",
            "Hospital C, Lyon, France",
        ]
        countries = chunker._extract_countries(locations)
        assert countries == ["France", "Germany"]

    def test_returns_sorted_countries(self, chunker):
        """Should return countries in sorted order."""
        locations = [
            "Hospital A, Berlin, Germany",
            "Hospital B, Paris, France",
            "Hospital C, Madrid, Spain",
        ]
        countries = chunker._extract_countries(locations)
        assert countries == ["France", "Germany", "Spain"]

    def test_handles_empty_locations(self, chunker):
        """Should handle empty locations list."""
        countries = chunker._extract_countries([])
        assert countries == []

    def test_handles_location_without_comma(self, chunker):
        """Should handle location string without comma."""
        locations = ["France"]
        countries = chunker._extract_countries(locations)
        assert countries == ["France"]

    def test_handles_location_with_extra_spaces(self, chunker):
        """Should handle location strings with extra spaces."""
        locations = ["Hospital A ,  Paris ,  France  "]
        countries = chunker._extract_countries(locations)
        assert countries == ["France"]

    def test_deduplicates_countries(self, chunker):
        """Should deduplicate countries from multiple locations."""
        locations = [
            "Hospital A, Paris, France",
            "Hospital B, Lyon, France",
            "Hospital C, Marseille, France",
        ]
        countries = chunker._extract_countries(locations)
        assert countries == ["France"]
