"""Unit tests for IntentDetector."""

import pytest

from src.intent_detector import IntentDetector, QueryIntent


class TestQueryIntent:
    """Tests for QueryIntent enum."""
    
    def test_enum_values(self):
        """Test that QueryIntent has all expected values."""
        assert QueryIntent.ELIGIBILITY.value == "eligibility"
        assert QueryIntent.OUTCOMES.value == "outcomes"
        assert QueryIntent.GENERAL.value == "general"
        assert QueryIntent.DESCRIPTION.value == "description"
    
    def test_enum_count(self):
        """Test that QueryIntent has exactly 4 values."""
        assert len(QueryIntent) == 4


class TestIntentDetectorDetectIntent:
    """Tests for IntentDetector.detect_intent()."""
    
    @pytest.fixture
    def detector(self):
        """Create an IntentDetector instance."""
        return IntentDetector()
    
    # Eligibility intent tests
    def test_detect_eligibility_with_eligible_keyword(self, detector):
        """Test detection of eligibility intent with 'eligible' keyword."""
        query = "Who is eligible for this trial?"
        assert detector.detect_intent(query) == QueryIntent.ELIGIBILITY
    
    def test_detect_eligibility_with_criteria_keyword(self, detector):
        """Test detection of eligibility intent with 'criteria' keyword."""
        query = "What are the criteria for enrollment?"
        assert detector.detect_intent(query) == QueryIntent.ELIGIBILITY
    
    def test_detect_eligibility_with_inclusion_keyword(self, detector):
        """Test detection of eligibility intent with 'inclusion' keyword."""
        query = "What are the inclusion requirements?"
        assert detector.detect_intent(query) == QueryIntent.ELIGIBILITY
    
    def test_detect_eligibility_with_exclusion_keyword(self, detector):
        """Test detection of eligibility intent with 'exclusion' keyword."""
        query = "What are the exclusion factors?"
        assert detector.detect_intent(query) == QueryIntent.ELIGIBILITY
    
    def test_detect_eligibility_with_qualify_keyword(self, detector):
        """Test detection of eligibility intent with 'qualify' keyword."""
        query = "Do I qualify for this study?"
        assert detector.detect_intent(query) == QueryIntent.ELIGIBILITY
    
    def test_detect_eligibility_with_requirements_keyword(self, detector):
        """Test detection of eligibility intent with 'requirements' keyword."""
        query = "What are the requirements to join?"
        assert detector.detect_intent(query) == QueryIntent.ELIGIBILITY
    
    def test_detect_eligibility_with_who_can_phrase(self, detector):
        """Test detection of eligibility intent with 'who can' phrase."""
        query = "Who can participate in this trial?"
        assert detector.detect_intent(query) == QueryIntent.ELIGIBILITY
    
    def test_detect_eligibility_with_age_keyword(self, detector):
        """Test detection of eligibility intent with 'age' keyword."""
        query = "What age do I need to be?"
        assert detector.detect_intent(query) == QueryIntent.ELIGIBILITY
    
    # Outcomes intent tests
    def test_detect_outcomes_with_outcome_keyword(self, detector):
        """Test detection of outcomes intent with 'outcome' keyword."""
        query = "What is the primary outcome of this study?"
        assert detector.detect_intent(query) == QueryIntent.OUTCOMES
    
    def test_detect_outcomes_with_result_keyword(self, detector):
        """Test detection of outcomes intent with 'result' keyword."""
        query = "What were the results of the trial?"
        assert detector.detect_intent(query) == QueryIntent.OUTCOMES
    
    def test_detect_outcomes_with_endpoint_keyword(self, detector):
        """Test detection of outcomes intent with 'endpoint' keyword."""
        query = "What are the study endpoints?"
        assert detector.detect_intent(query) == QueryIntent.OUTCOMES
    
    def test_detect_outcomes_with_measure_keyword(self, detector):
        """Test detection of outcomes intent with 'measure' keyword."""
        query = "How do they measure success?"
        assert detector.detect_intent(query) == QueryIntent.OUTCOMES
    
    def test_detect_outcomes_with_efficacy_keyword(self, detector):
        """Test detection of outcomes intent with 'efficacy' keyword."""
        query = "What is the efficacy of the treatment?"
        assert detector.detect_intent(query) == QueryIntent.OUTCOMES
    
    def test_detect_outcomes_with_effect_keyword(self, detector):
        """Test detection of outcomes intent with 'effect' keyword."""
        query = "What are the effects of the drug?"
        assert detector.detect_intent(query) == QueryIntent.OUTCOMES
    
    # Description intent tests
    def test_detect_description_with_intervention_keyword(self, detector):
        """Test detection of description intent with 'intervention' keyword."""
        query = "What intervention is being tested?"
        assert detector.detect_intent(query) == QueryIntent.DESCRIPTION
    
    def test_detect_description_with_treatment_keyword(self, detector):
        """Test detection of description intent with 'treatment' keyword."""
        query = "What treatment is used in this trial?"
        assert detector.detect_intent(query) == QueryIntent.DESCRIPTION
    
    def test_detect_description_with_drug_keyword(self, detector):
        """Test detection of description intent with 'drug' keyword."""
        query = "What drug is being studied?"
        assert detector.detect_intent(query) == QueryIntent.DESCRIPTION
    
    def test_detect_description_with_procedure_keyword(self, detector):
        """Test detection of description intent with 'procedure' keyword."""
        query = "What is the procedure involved?"
        assert detector.detect_intent(query) == QueryIntent.DESCRIPTION
    
    def test_detect_description_with_methodology_keyword(self, detector):
        """Test detection of description intent with 'methodology' keyword."""
        query = "What is the methodology of the study?"
        assert detector.detect_intent(query) == QueryIntent.DESCRIPTION
    
    def test_detect_description_with_protocol_keyword(self, detector):
        """Test detection of description intent with 'protocol' keyword."""
        query = "What is the study protocol?"
        assert detector.detect_intent(query) == QueryIntent.DESCRIPTION
    
    # General intent tests
    def test_detect_general_with_no_keywords(self, detector):
        """Test detection of general intent when no specific keywords match."""
        query = "Tell me about Alzheimer's trials in France"
        assert detector.detect_intent(query) == QueryIntent.GENERAL
    
    def test_detect_general_with_empty_query(self, detector):
        """Test detection of general intent with empty query."""
        query = ""
        assert detector.detect_intent(query) == QueryIntent.GENERAL
    
    def test_detect_general_with_unrelated_query(self, detector):
        """Test detection of general intent with unrelated query."""
        query = "How many trials are there?"
        assert detector.detect_intent(query) == QueryIntent.GENERAL
    
    # Case insensitivity tests
    def test_detect_intent_case_insensitive_uppercase(self, detector):
        """Test that intent detection is case insensitive (uppercase)."""
        query = "WHO IS ELIGIBLE FOR THIS TRIAL?"
        assert detector.detect_intent(query) == QueryIntent.ELIGIBILITY
    
    def test_detect_intent_case_insensitive_mixed(self, detector):
        """Test that intent detection is case insensitive (mixed case)."""
        query = "What Are The OUTCOMES?"
        assert detector.detect_intent(query) == QueryIntent.OUTCOMES


class TestIntentDetectorBuildMetadataFilter:
    """Tests for IntentDetector.build_metadata_filter()."""
    
    @pytest.fixture
    def detector(self):
        """Create an IntentDetector instance."""
        return IntentDetector()
    
    def test_build_filter_for_eligibility_intent(self, detector):
        """Test that eligibility intent returns eligibility section filter."""
        result = detector.build_metadata_filter(QueryIntent.ELIGIBILITY)
        assert result == {"section_type": "eligibility"}
    
    def test_build_filter_for_outcomes_intent(self, detector):
        """Test that outcomes intent returns outcomes section filter."""
        result = detector.build_metadata_filter(QueryIntent.OUTCOMES)
        assert result == {"section_type": "outcomes"}
    
    def test_build_filter_for_description_intent(self, detector):
        """Test that description intent returns description section filter."""
        result = detector.build_metadata_filter(QueryIntent.DESCRIPTION)
        assert result == {"section_type": "description"}
    
    def test_build_filter_for_general_intent(self, detector):
        """Test that general intent returns None (no filter)."""
        result = detector.build_metadata_filter(QueryIntent.GENERAL)
        assert result is None


class TestIntentDetectorIntegration:
    """Integration tests for detect_intent and build_metadata_filter together."""
    
    @pytest.fixture
    def detector(self):
        """Create an IntentDetector instance."""
        return IntentDetector()
    
    def test_eligibility_query_produces_eligibility_filter(self, detector):
        """Test full flow: eligibility query -> eligibility filter."""
        query = "What are the eligibility criteria?"
        intent = detector.detect_intent(query)
        filter_result = detector.build_metadata_filter(intent)
        
        assert intent == QueryIntent.ELIGIBILITY
        assert filter_result == {"section_type": "eligibility"}
    
    def test_outcomes_query_produces_outcomes_filter(self, detector):
        """Test full flow: outcomes query -> outcomes filter."""
        query = "What are the primary outcomes?"
        intent = detector.detect_intent(query)
        filter_result = detector.build_metadata_filter(intent)
        
        assert intent == QueryIntent.OUTCOMES
        assert filter_result == {"section_type": "outcomes"}
    
    def test_description_query_produces_description_filter(self, detector):
        """Test full flow: description query -> description filter."""
        query = "What drug is being tested?"
        intent = detector.detect_intent(query)
        filter_result = detector.build_metadata_filter(intent)
        
        assert intent == QueryIntent.DESCRIPTION
        assert filter_result == {"section_type": "description"}
    
    def test_general_query_produces_no_filter(self, detector):
        """Test full flow: general query -> no filter."""
        query = "Tell me about clinical trials"
        intent = detector.detect_intent(query)
        filter_result = detector.build_metadata_filter(intent)
        
        assert intent == QueryIntent.GENERAL
        assert filter_result is None
