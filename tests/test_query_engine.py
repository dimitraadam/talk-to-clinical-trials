"""Unit tests for QueryEngine."""

import pytest
from unittest.mock import MagicMock, patch

from src.embedding_service import EmbeddingService
from src.intent_detector import IntentDetector, QueryIntent
from src.models import Citation, QueryResponse, SearchResult, TrialChunk
from src.query_engine import QueryEngine
from src.vector_store import VectorStore


class TestQueryEngineInit:
    """Tests for QueryEngine initialization."""
    
    def test_init_with_default_model(self):
        """Test initialization with default LLM model."""
        embedding_service = MagicMock(spec=EmbeddingService)
        vector_store = MagicMock(spec=VectorStore)
        intent_detector = MagicMock(spec=IntentDetector)
        
        with patch("src.query_engine.OpenAI"):
            engine = QueryEngine(
                embedding_service=embedding_service,
                vector_store=vector_store,
                intent_detector=intent_detector
            )
        
        assert engine.embedding_service == embedding_service
        assert engine.vector_store == vector_store
        assert engine.intent_detector == intent_detector
        assert engine.llm_model == "gpt-4o-mini"
    
    def test_init_with_custom_model(self):
        """Test initialization with custom LLM model."""
        embedding_service = MagicMock(spec=EmbeddingService)
        vector_store = MagicMock(spec=VectorStore)
        intent_detector = MagicMock(spec=IntentDetector)
        
        with patch("src.query_engine.OpenAI"):
            engine = QueryEngine(
                embedding_service=embedding_service,
                vector_store=vector_store,
                intent_detector=intent_detector,
                llm_model="gpt-4"
            )
        
        assert engine.llm_model == "gpt-4"


class TestQueryEngineProcessQuery:
    """Tests for QueryEngine.process_query()."""
    
    @pytest.fixture
    def mock_embedding_service(self):
        """Create a mock embedding service."""
        service = MagicMock(spec=EmbeddingService)
        service.embed_text.return_value = [0.1] * 1536
        return service
    
    @pytest.fixture
    def mock_vector_store(self):
        """Create a mock vector store."""
        return MagicMock(spec=VectorStore)
    
    @pytest.fixture
    def mock_intent_detector(self):
        """Create a mock intent detector."""
        detector = MagicMock(spec=IntentDetector)
        detector.detect_intent.return_value = QueryIntent.GENERAL
        detector.build_metadata_filter.return_value = None
        return detector
    
    @pytest.fixture
    def sample_chunks(self):
        """Create sample search results."""
        chunk1 = TrialChunk(
            chunk_id="NCT12345678_overview",
            nct_id="NCT12345678",
            section_type="overview",
            content="Title: Alzheimer's Treatment Study\nPhase: Phase 2\nStatus: Recruiting",
            metadata={"nct_id": "NCT12345678", "section_type": "overview", "title": "Alzheimer's Treatment Study"}
        )
        chunk2 = TrialChunk(
            chunk_id="NCT87654321_eligibility",
            nct_id="NCT87654321",
            section_type="eligibility",
            content="Title: Memory Enhancement Trial\nInclusion: Adults 50-80 years",
            metadata={"nct_id": "NCT87654321", "section_type": "eligibility", "title": "Memory Enhancement Trial"}
        )
        return [
            SearchResult(chunk=chunk1, score=0.85),
            SearchResult(chunk=chunk2, score=0.72)
        ]
    
    @pytest.fixture
    def engine(self, mock_embedding_service, mock_vector_store, mock_intent_detector):
        """Create a QueryEngine with mocked dependencies."""
        with patch("src.query_engine.OpenAI") as mock_openai:
            mock_client = MagicMock()
            mock_openai.return_value = mock_client
            
            engine = QueryEngine(
                embedding_service=mock_embedding_service,
                vector_store=mock_vector_store,
                intent_detector=mock_intent_detector
            )
            engine.client = mock_client
            return engine
    
    def test_process_query_empty_question(self, engine):
        """Test that empty question returns appropriate message."""
        response = engine.process_query("")
        
        assert isinstance(response, QueryResponse)
        assert "Please provide a question" in response.answer
        assert response.citations == []
    
    def test_process_query_whitespace_only(self, engine):
        """Test that whitespace-only question returns appropriate message."""
        response = engine.process_query("   ")
        
        assert isinstance(response, QueryResponse)
        assert "Please provide a question" in response.answer
        assert response.citations == []

    def test_process_query_no_results_found(
        self, engine, mock_embedding_service, mock_vector_store, mock_intent_detector
    ):
        """Test that no results returns user-friendly message."""
        mock_vector_store.search.return_value = []
        
        response = engine.process_query("What are the eligibility criteria for Alzheimer's trials?")
        
        assert isinstance(response, QueryResponse)
        assert "couldn't find any matching" in response.answer
        assert "refining your question" in response.answer
        assert response.citations == []
    
    def test_process_query_out_of_scope(
        self, engine, mock_embedding_service, mock_vector_store, mock_intent_detector
    ):
        """Test that out-of-scope query returns appropriate message."""
        # Return low-score results for an unrelated query
        low_score_chunk = TrialChunk(
            chunk_id="NCT12345678_overview",
            nct_id="NCT12345678",
            section_type="overview",
            content="Some content",
            metadata={"nct_id": "NCT12345678", "section_type": "overview"}
        )
        mock_vector_store.search.return_value = [
            SearchResult(chunk=low_score_chunk, score=0.1)
        ]
        
        response = engine.process_query("What is the weather like today?")
        
        assert isinstance(response, QueryResponse)
        assert "outside the scope" in response.answer
        assert response.citations == []
    
    def test_process_query_successful(
        self, engine, mock_embedding_service, mock_vector_store, 
        mock_intent_detector, sample_chunks
    ):
        """Test successful query processing with results."""
        mock_vector_store.search.return_value = sample_chunks
        
        # Mock LLM response
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Based on the trials, the eligibility criteria include..."
        engine.client.chat.completions.create.return_value = mock_response
        
        response = engine.process_query("What are the eligibility criteria for Alzheimer's trials?")
        
        assert isinstance(response, QueryResponse)
        assert response.answer == "Based on the trials, the eligibility criteria include..."
        assert len(response.citations) == 2
        assert response.citations[0].nct_id == "NCT12345678"
        assert response.citations[1].nct_id == "NCT87654321"
    
    def test_process_query_calls_embedding_service(
        self, engine, mock_embedding_service, mock_vector_store, 
        mock_intent_detector, sample_chunks
    ):
        """Test that process_query calls embedding service with question."""
        mock_vector_store.search.return_value = sample_chunks
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Answer"
        engine.client.chat.completions.create.return_value = mock_response
        
        engine.process_query("What trials are recruiting?")
        
        mock_embedding_service.embed_text.assert_called_once_with("What trials are recruiting?")
    
    def test_process_query_calls_intent_detector(
        self, engine, mock_embedding_service, mock_vector_store, 
        mock_intent_detector, sample_chunks
    ):
        """Test that process_query calls intent detector."""
        mock_vector_store.search.return_value = sample_chunks
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Answer"
        engine.client.chat.completions.create.return_value = mock_response
        
        engine.process_query("What are the eligibility criteria?")
        
        mock_intent_detector.detect_intent.assert_called_once_with("What are the eligibility criteria?")
    
    def test_process_query_uses_metadata_filter(
        self, engine, mock_embedding_service, mock_vector_store, 
        mock_intent_detector, sample_chunks
    ):
        """Test that process_query uses metadata filter from intent detector."""
        mock_intent_detector.detect_intent.return_value = QueryIntent.ELIGIBILITY
        mock_intent_detector.build_metadata_filter.return_value = {"section_type": "eligibility"}
        mock_vector_store.search.return_value = sample_chunks
        
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Answer"
        engine.client.chat.completions.create.return_value = mock_response
        
        engine.process_query("What are the eligibility criteria?")
        
        mock_vector_store.search.assert_called_once()
        call_kwargs = mock_vector_store.search.call_args[1]
        assert call_kwargs["metadata_filter"] == {"section_type": "eligibility"}
        assert call_kwargs["top_k"] == 5


class TestQueryEngineIsInScope:
    """Tests for QueryEngine._is_in_scope()."""
    
    @pytest.fixture
    def engine(self):
        """Create a QueryEngine with mocked dependencies."""
        with patch("src.query_engine.OpenAI"):
            return QueryEngine(
                embedding_service=MagicMock(spec=EmbeddingService),
                vector_store=MagicMock(spec=VectorStore),
                intent_detector=MagicMock(spec=IntentDetector)
            )
    
    @pytest.fixture
    def high_score_chunks(self):
        """Create search results with high similarity scores."""
        chunk = TrialChunk(
            chunk_id="NCT12345678_overview",
            nct_id="NCT12345678",
            section_type="overview",
            content="Content",
            metadata={}
        )
        return [SearchResult(chunk=chunk, score=0.85)]
    
    @pytest.fixture
    def low_score_chunks(self):
        """Create search results with low similarity scores."""
        chunk = TrialChunk(
            chunk_id="NCT12345678_overview",
            nct_id="NCT12345678",
            section_type="overview",
            content="Content",
            metadata={}
        )
        return [SearchResult(chunk=chunk, score=0.1)]
    
    def test_in_scope_with_alzheimer_keyword(self, engine, low_score_chunks):
        """Test that query with 'alzheimer' keyword is in scope."""
        assert engine._is_in_scope("Tell me about Alzheimer's trials", low_score_chunks) is True
    
    def test_in_scope_with_trial_keyword(self, engine, low_score_chunks):
        """Test that query with 'trial' keyword is in scope."""
        assert engine._is_in_scope("What clinical trials are available?", low_score_chunks) is True
    
    def test_in_scope_with_eligibility_keyword(self, engine, low_score_chunks):
        """Test that query with 'eligibility' keyword is in scope."""
        assert engine._is_in_scope("What are the eligibility requirements?", low_score_chunks) is True
    
    def test_in_scope_with_france_keyword(self, engine, low_score_chunks):
        """Test that query with 'france' keyword is in scope."""
        assert engine._is_in_scope("Studies in France", low_score_chunks) is True
    
    def test_in_scope_with_high_similarity_score(self, engine, high_score_chunks):
        """Test that query with high similarity score is in scope."""
        assert engine._is_in_scope("Random question", high_score_chunks) is True
    
    def test_out_of_scope_no_keywords_low_score(self, engine, low_score_chunks):
        """Test that query without keywords and low score is out of scope."""
        assert engine._is_in_scope("What is the weather today?", low_score_chunks) is False
    
    def test_out_of_scope_no_chunks(self, engine):
        """Test that query without keywords and no chunks is out of scope."""
        assert engine._is_in_scope("What is the weather today?", []) is False
    
    def test_in_scope_case_insensitive(self, engine, low_score_chunks):
        """Test that keyword matching is case insensitive."""
        assert engine._is_in_scope("ALZHEIMER'S DISEASE", low_score_chunks) is True
        assert engine._is_in_scope("Clinical TRIALS", low_score_chunks) is True


class TestQueryEngineBuildPrompt:
    """Tests for QueryEngine._build_prompt()."""
    
    @pytest.fixture
    def engine(self):
        """Create a QueryEngine with mocked dependencies."""
        with patch("src.query_engine.OpenAI"):
            return QueryEngine(
                embedding_service=MagicMock(spec=EmbeddingService),
                vector_store=MagicMock(spec=VectorStore),
                intent_detector=MagicMock(spec=IntentDetector)
            )
    
    @pytest.fixture
    def sample_chunks(self):
        """Create sample search results for prompt building."""
        chunk1 = TrialChunk(
            chunk_id="NCT12345678_overview",
            nct_id="NCT12345678",
            section_type="overview",
            content="Title: Alzheimer's Treatment Study\nPhase: Phase 2",
            metadata={"nct_id": "NCT12345678", "section_type": "overview"}
        )
        chunk2 = TrialChunk(
            chunk_id="NCT87654321_eligibility",
            nct_id="NCT87654321",
            section_type="eligibility",
            content="Inclusion: Adults 50-80 years\nExclusion: Severe conditions",
            metadata={"nct_id": "NCT87654321", "section_type": "eligibility"}
        )
        return [
            SearchResult(chunk=chunk1, score=0.85),
            SearchResult(chunk=chunk2, score=0.72)
        ]
    
    def test_build_prompt_contains_question(self, engine, sample_chunks):
        """Test that prompt contains the original question."""
        question = "What are the eligibility criteria?"
        prompt = engine._build_prompt(question, sample_chunks)
        
        assert question in prompt
    
    def test_build_prompt_contains_all_chunk_content(self, engine, sample_chunks):
        """Test that prompt contains content from all chunks."""
        prompt = engine._build_prompt("Test question", sample_chunks)
        
        assert "Alzheimer's Treatment Study" in prompt
        assert "Adults 50-80 years" in prompt
    
    def test_build_prompt_contains_nct_ids(self, engine, sample_chunks):
        """Test that prompt contains NCT IDs from chunks."""
        prompt = engine._build_prompt("Test question", sample_chunks)
        
        assert "NCT12345678" in prompt
        assert "NCT87654321" in prompt
    
    def test_build_prompt_contains_section_types(self, engine, sample_chunks):
        """Test that prompt contains section types from chunks."""
        prompt = engine._build_prompt("Test question", sample_chunks)
        
        assert "overview" in prompt
        assert "eligibility" in prompt
    
    def test_build_prompt_has_source_labels(self, engine, sample_chunks):
        """Test that prompt has source labels for each chunk."""
        prompt = engine._build_prompt("Test question", sample_chunks)
        
        assert "[Source 1]" in prompt
        assert "[Source 2]" in prompt
    
    def test_build_prompt_empty_chunks(self, engine):
        """Test prompt building with empty chunks list."""
        prompt = engine._build_prompt("Test question", [])
        
        assert "Test question" in prompt
        assert "CONTEXT:" in prompt


class TestQueryEngineExtractCitations:
    """Tests for QueryEngine._extract_citations()."""
    
    @pytest.fixture
    def engine(self):
        """Create a QueryEngine with mocked dependencies."""
        with patch("src.query_engine.OpenAI"):
            return QueryEngine(
                embedding_service=MagicMock(spec=EmbeddingService),
                vector_store=MagicMock(spec=VectorStore),
                intent_detector=MagicMock(spec=IntentDetector)
            )
    
    def test_extract_citations_from_chunks(self, engine):
        """Test extracting citations from search results."""
        chunk1 = TrialChunk(
            chunk_id="NCT12345678_overview",
            nct_id="NCT12345678",
            section_type="overview",
            content="Title: Study A\nContent here",
            metadata={"nct_id": "NCT12345678", "section_type": "overview", "title": "Study A"}
        )
        chunk2 = TrialChunk(
            chunk_id="NCT87654321_eligibility",
            nct_id="NCT87654321",
            section_type="eligibility",
            content="Title: Study B\nContent here",
            metadata={"nct_id": "NCT87654321", "section_type": "eligibility", "title": "Study B"}
        )
        chunks = [
            SearchResult(chunk=chunk1, score=0.85),
            SearchResult(chunk=chunk2, score=0.72)
        ]
        
        citations = engine._extract_citations(chunks)
        
        assert len(citations) == 2
        assert citations[0].nct_id == "NCT12345678"
        assert citations[0].title == "Study A"
        assert citations[0].section_type == "overview"
        assert citations[1].nct_id == "NCT87654321"
        assert citations[1].title == "Study B"
        assert citations[1].section_type == "eligibility"
    
    def test_extract_citations_deduplicates_nct_ids(self, engine):
        """Test that citations are deduplicated by NCT ID."""
        chunk1 = TrialChunk(
            chunk_id="NCT12345678_overview",
            nct_id="NCT12345678",
            section_type="overview",
            content="Content",
            metadata={"nct_id": "NCT12345678", "section_type": "overview", "title": "Study A"}
        )
        chunk2 = TrialChunk(
            chunk_id="NCT12345678_eligibility",
            nct_id="NCT12345678",
            section_type="eligibility",
            content="Content",
            metadata={"nct_id": "NCT12345678", "section_type": "eligibility", "title": "Study A"}
        )
        chunks = [
            SearchResult(chunk=chunk1, score=0.85),
            SearchResult(chunk=chunk2, score=0.72)
        ]
        
        citations = engine._extract_citations(chunks)
        
        assert len(citations) == 1
        assert citations[0].nct_id == "NCT12345678"
    
    def test_extract_citations_empty_chunks(self, engine):
        """Test extracting citations from empty chunks list."""
        citations = engine._extract_citations([])
        
        assert citations == []
    
    def test_extract_citations_title_from_content(self, engine):
        """Test extracting title from content when not in metadata."""
        chunk = TrialChunk(
            chunk_id="NCT12345678_overview",
            nct_id="NCT12345678",
            section_type="overview",
            content="Title: Extracted Title\nOther content",
            metadata={"nct_id": "NCT12345678", "section_type": "overview"}
        )
        chunks = [SearchResult(chunk=chunk, score=0.85)]
        
        citations = engine._extract_citations(chunks)
        
        assert len(citations) == 1
        assert citations[0].title == "Extracted Title"
    
    def test_extract_citations_no_title_available(self, engine):
        """Test extracting citations when no title is available."""
        chunk = TrialChunk(
            chunk_id="NCT12345678_overview",
            nct_id="NCT12345678",
            section_type="overview",
            content="No title line here",
            metadata={"nct_id": "NCT12345678", "section_type": "overview"}
        )
        chunks = [SearchResult(chunk=chunk, score=0.85)]
        
        citations = engine._extract_citations(chunks)
        
        assert len(citations) == 1
        assert citations[0].title == ""


class TestQueryEngineExtractTitleFromContent:
    """Tests for QueryEngine._extract_title_from_content()."""
    
    @pytest.fixture
    def engine(self):
        """Create a QueryEngine with mocked dependencies."""
        with patch("src.query_engine.OpenAI"):
            return QueryEngine(
                embedding_service=MagicMock(spec=EmbeddingService),
                vector_store=MagicMock(spec=VectorStore),
                intent_detector=MagicMock(spec=IntentDetector)
            )
    
    def test_extract_title_found(self, engine):
        """Test extracting title when present in content."""
        content = "Title: My Clinical Trial\nPhase: Phase 2\nStatus: Recruiting"
        
        title = engine._extract_title_from_content(content)
        
        assert title == "My Clinical Trial"
    
    def test_extract_title_not_found(self, engine):
        """Test extracting title when not present in content."""
        content = "Phase: Phase 2\nStatus: Recruiting"
        
        title = engine._extract_title_from_content(content)
        
        assert title == ""
    
    def test_extract_title_empty_content(self, engine):
        """Test extracting title from empty content."""
        title = engine._extract_title_from_content("")
        
        assert title == ""
    
    def test_extract_title_with_whitespace(self, engine):
        """Test extracting title with extra whitespace."""
        content = "Title:   Spaced Title   \nOther content"
        
        title = engine._extract_title_from_content(content)
        
        assert title == "Spaced Title"
