"""Unit tests for TrialNormalizer."""

import pytest
from src.normalizer import TrialNormalizer
from src.models import NormalizedTrial


class TestTrialNormalizer:
    """Tests for TrialNormalizer class."""

    def setup_method(self):
        """Set up test fixtures."""
        self.normalizer = TrialNormalizer()

    def test_normalize_complete_trial(self):
        """Test normalizing a complete trial with all fields."""
        raw_trial = {
            "protocolSection": {
                "identificationModule": {
                    "nctId": "NCT12345678",
                    "briefTitle": "Study of Drug X for Alzheimer's Disease"
                },
                "statusModule": {
                    "overallStatus": "Recruiting",
                    "startDateStruct": {"date": "2020-01-15"},
                    "completionDateStruct": {"date": "2025-12-31"}
                },
                "descriptionModule": {
                    "briefSummary": "This study evaluates Drug X in patients with Alzheimer's.",
                    "detailedDescription": "A detailed description of the study protocol."
                },
                "eligibilityModule": {
                    "eligibilityCriteria": "Inclusion Criteria:\n- Age 50-85\n- Diagnosed with Alzheimer's\nExclusion Criteria:\n- Severe cardiac disease\n- Pregnancy",
                    "minimumAge": "50 Years",
                    "maximumAge": "85 Years"
                },
                "outcomesModule": {
                    "primaryOutcomes": [
                        {"measure": "ADAS-Cog Score", "description": "Change from baseline", "timeFrame": "12 months"}
                    ],
                    "secondaryOutcomes": [
                        {"measure": "CDR-SB", "description": "Clinical Dementia Rating", "timeFrame": "12 months"}
                    ]
                },
                "contactsLocationsModule": {
                    "locations": [
                        {"facility": "Paris Hospital", "city": "Paris", "country": "France"}
                    ]
                },
                "sponsorCollaboratorsModule": {
                    "leadSponsor": {"name": "Pharma Corp"}
                },
                "armsInterventionsModule": {
                    "interventions": [
                        {"type": "Drug", "name": "Drug X", "description": "10mg daily"}
                    ]
                },
                "designModule": {
                    "studyType": "Interventional",
                    "phases": ["Phase 2"]
                }
            }
        }

        result = self.normalizer.normalize(raw_trial)

        assert isinstance(result, NormalizedTrial)
        assert result.nct_id == "NCT12345678"
        assert result.title == "Study of Drug X for Alzheimer's Disease"
        assert result.study_type == "Interventional"
        assert result.phase == "Phase 2"
        assert result.recruitment_status == "Recruiting"
        assert result.age_range == "50 Years to 85 Years"
        assert result.locations == ["Paris Hospital, Paris, France"]
        assert result.brief_summary == "This study evaluates Drug X in patients with Alzheimer's."
        assert result.detailed_description == "A detailed description of the study protocol."
        assert result.inclusion_criteria == ["Age 50-85", "Diagnosed with Alzheimer's"]
        assert result.exclusion_criteria == ["Severe cardiac disease", "Pregnancy"]
        assert len(result.primary_outcomes) == 1
        assert "ADAS-Cog Score" in result.primary_outcomes[0]
        assert len(result.secondary_outcomes) == 1
        assert "CDR-SB" in result.secondary_outcomes[0]
        assert result.sponsor == "Pharma Corp"
        assert result.start_date == "2020-01-15"
        assert result.completion_date == "2025-12-31"
        assert len(result.interventions) == 1
        assert "Drug X" in result.interventions[0]

    def test_normalize_minimal_trial(self):
        """Test normalizing a trial with minimal fields."""
        raw_trial = {
            "protocolSection": {
                "identificationModule": {
                    "nctId": "NCT00000001",
                    "briefTitle": "Minimal Study"
                },
                "statusModule": {
                    "overallStatus": "Completed",
                    "startDateStruct": {"date": "2015-06-01"}
                }
            }
        }

        result = self.normalizer.normalize(raw_trial)

        assert result.nct_id == "NCT00000001"
        assert result.title == "Minimal Study"
        assert result.recruitment_status == "Completed"
        assert result.start_date == "2015-06-01"
        assert result.completion_date is None
        assert result.phase is None
        assert result.locations == []
        assert result.inclusion_criteria == []
        assert result.exclusion_criteria == []

    def test_normalize_empty_trial(self):
        """Test normalizing an empty trial."""
        raw_trial = {}

        result = self.normalizer.normalize(raw_trial)

        assert result.nct_id == ""
        assert result.title == ""
        assert result.locations == []
        assert result.inclusion_criteria == []
        assert result.exclusion_criteria == []


class TestExtractEligibilityCriteria:
    """Tests for _extract_eligibility_criteria method."""

    def setup_method(self):
        """Set up test fixtures."""
        self.normalizer = TrialNormalizer()

    def test_standard_format(self):
        """Test parsing standard inclusion/exclusion format."""
        criteria_text = """Inclusion Criteria:
- Age 18 or older
- Diagnosis of Alzheimer's disease

Exclusion Criteria:
- Severe cardiac disease
- Current pregnancy"""

        inclusion, exclusion = self.normalizer._extract_eligibility_criteria(criteria_text)

        assert len(inclusion) == 2
        assert "Age 18 or older" in inclusion
        assert "Diagnosis of Alzheimer's disease" in inclusion
        assert len(exclusion) == 2
        assert "Severe cardiac disease" in exclusion
        assert "Current pregnancy" in exclusion

    def test_numbered_list_format(self):
        """Test parsing numbered list format."""
        criteria_text = """Inclusion Criteria:
1. Must be 50 years or older
2. Must have mild cognitive impairment

Exclusion Criteria:
1. History of stroke
2. Active cancer"""

        inclusion, exclusion = self.normalizer._extract_eligibility_criteria(criteria_text)

        assert len(inclusion) == 2
        assert len(exclusion) == 2

    def test_bullet_point_format(self):
        """Test parsing bullet point format."""
        criteria_text = """Inclusion Criteria:
• Adult patients
• Confirmed diagnosis

Exclusion Criteria:
• Pregnant women
• Severe illness"""

        inclusion, exclusion = self.normalizer._extract_eligibility_criteria(criteria_text)

        assert len(inclusion) == 2
        assert len(exclusion) == 2

    def test_empty_criteria(self):
        """Test parsing empty criteria text."""
        inclusion, exclusion = self.normalizer._extract_eligibility_criteria("")

        assert inclusion == []
        assert exclusion == []

    def test_only_inclusion(self):
        """Test parsing criteria with only inclusion section."""
        criteria_text = """Inclusion Criteria:
- Must be adult
- Must consent"""

        inclusion, exclusion = self.normalizer._extract_eligibility_criteria(criteria_text)

        assert len(inclusion) == 2
        assert exclusion == []

    def test_multiline_criterion(self):
        """Test parsing criteria that span multiple lines."""
        criteria_text = """Inclusion Criteria:
- Must be diagnosed with Alzheimer's disease
  as confirmed by a neurologist
- Age 50 or older

Exclusion Criteria:
- Severe cardiac disease"""

        inclusion, exclusion = self.normalizer._extract_eligibility_criteria(criteria_text)

        assert len(inclusion) == 2
        assert "as confirmed by a neurologist" in inclusion[0]
        assert len(exclusion) == 1


class TestExtractLocations:
    """Tests for _extract_locations method."""

    def setup_method(self):
        """Set up test fixtures."""
        self.normalizer = TrialNormalizer()

    def test_complete_location(self):
        """Test extracting location with all fields."""
        locations = [
            {
                "facility": "University Hospital",
                "city": "Paris",
                "state": "Île-de-France",
                "country": "France"
            }
        ]

        result = self.normalizer._extract_locations(locations)

        assert len(result) == 1
        assert result[0] == "University Hospital, Paris, Île-de-France, France"

    def test_partial_location(self):
        """Test extracting location with some fields missing."""
        locations = [
            {"city": "Lyon", "country": "France"}
        ]

        result = self.normalizer._extract_locations(locations)

        assert len(result) == 1
        assert result[0] == "Lyon, France"

    def test_multiple_locations(self):
        """Test extracting multiple locations."""
        locations = [
            {"facility": "Hospital A", "city": "Paris", "country": "France"},
            {"facility": "Hospital B", "city": "Lyon", "country": "France"}
        ]

        result = self.normalizer._extract_locations(locations)

        assert len(result) == 2

    def test_empty_locations(self):
        """Test extracting from empty locations list."""
        result = self.normalizer._extract_locations([])

        assert result == []


class TestFormatAgeRange:
    """Tests for _format_age_range method."""

    def setup_method(self):
        """Set up test fixtures."""
        self.normalizer = TrialNormalizer()

    def test_both_ages(self):
        """Test formatting with both min and max age."""
        result = self.normalizer._format_age_range("18 Years", "65 Years")
        assert result == "18 Years to 65 Years"

    def test_only_min_age(self):
        """Test formatting with only min age."""
        result = self.normalizer._format_age_range("18 Years", "")
        assert result == "18 Years and older"

    def test_only_max_age(self):
        """Test formatting with only max age."""
        result = self.normalizer._format_age_range("", "65 Years")
        assert result == "Up to 65 Years"

    def test_no_ages(self):
        """Test formatting with no ages specified."""
        result = self.normalizer._format_age_range("", "")
        assert result == "Not specified"


class TestExtractOutcomes:
    """Tests for _extract_outcomes method."""

    def setup_method(self):
        """Set up test fixtures."""
        self.normalizer = TrialNormalizer()

    def test_complete_outcome(self):
        """Test extracting outcome with all fields."""
        outcomes = [
            {
                "measure": "ADAS-Cog Score",
                "description": "Change from baseline",
                "timeFrame": "12 months"
            }
        ]

        result = self.normalizer._extract_outcomes(outcomes)

        assert len(result) == 1
        assert "ADAS-Cog Score" in result[0]
        assert "Change from baseline" in result[0]
        assert "12 months" in result[0]

    def test_minimal_outcome(self):
        """Test extracting outcome with only measure."""
        outcomes = [{"measure": "Cognitive Score"}]

        result = self.normalizer._extract_outcomes(outcomes)

        assert len(result) == 1
        assert result[0] == "Cognitive Score"

    def test_empty_outcomes(self):
        """Test extracting from empty outcomes list."""
        result = self.normalizer._extract_outcomes([])
        assert result == []


class TestExtractInterventions:
    """Tests for _extract_interventions method."""

    def setup_method(self):
        """Set up test fixtures."""
        self.normalizer = TrialNormalizer()

    def test_complete_intervention(self):
        """Test extracting intervention with all fields."""
        interventions = [
            {
                "type": "Drug",
                "name": "Donepezil",
                "description": "10mg daily oral administration"
            }
        ]

        result = self.normalizer._extract_interventions(interventions)

        assert len(result) == 1
        assert "[Drug]" in result[0]
        assert "Donepezil" in result[0]
        assert "10mg daily" in result[0]

    def test_minimal_intervention(self):
        """Test extracting intervention with only name."""
        interventions = [{"name": "Placebo"}]

        result = self.normalizer._extract_interventions(interventions)

        assert len(result) == 1
        assert "Placebo" in result[0]

    def test_empty_interventions(self):
        """Test extracting from empty interventions list."""
        result = self.normalizer._extract_interventions([])
        assert result == []
