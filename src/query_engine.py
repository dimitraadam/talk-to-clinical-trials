"""Query engine for orchestrating the RAG pipeline."""

import os
import logging
from google import genai

from embedding_service import EmbeddingService
from intent_detector import IntentDetector
from models import Citation, QueryResponse, SearchResult
from vector_store import VectorStore

# Configure logging
logger = logging.getLogger(__name__)


class QueryEngine:
    """Orchestrates the RAG pipeline from query to response."""
    
    SIMILARITY_THRESHOLD = 0.3
    
    IN_SCOPE_KEYWORDS = [
        "alzheimer", "dementia", "cognitive", "memory", "trial", "trials",
        "study", "studies", "clinical", "treatment", "drug", "therapy",
        "patient", "participant", "eligibility",
        "criteria", "outcome", "outcomes", "intervention", "phase",
        "recruiting", "enrollment", "sponsor", "placebo"
    ]
    
    SYSTEM_PROMPT = """You are a helpful assistant that answers questions about Alzheimer's clinical trials. 
You MUST only use the information provided in the context below to answer questions.
Do NOT make up or fabricate any clinical trial information that is not present in the provided context.
If the context does not contain enough information to answer the question, say so clearly.
Keep your answer concise. Provide a brief summary of why these trials are relevant to the question, then list the trial NCT IDs.
Do NOT write a detailed justification for each trial individually."""

    def __init__(
        self,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
        intent_detector: IntentDetector,
        llm_model: str = "gemini-2.5-flash",
    ):
        """Initialize query engine with dependencies."""
        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.intent_detector = intent_detector
        self.llm_model = llm_model
        
        api_key = os.environ.get("GOOGLE_API_KEY")
        self.client = genai.Client(api_key=api_key)
        logger.info(f"QueryEngine initialized with model: {llm_model}")

    def process_query(self, question: str) -> QueryResponse:
        """Process user question and return response with citations."""
        logger.info(f"Processing query: {question}")

        if not question or not question.strip():
            logger.warning("Empty query received")
            return QueryResponse(
                answer="Please provide a question about Alzheimer's clinical trials.",
                citations=[]
            )
        
        # Step 1: Generate embedding
        logger.debug("Generating query embedding...")
        query_embedding = self.embedding_service.embed_text(question)
        logger.debug(f"Query embedding generated with dimension: {len(query_embedding)}")

        # Step 2: Detect intent and build filter
        logger.debug("Detecting intent...")
        intent = self.intent_detector.detect_intent(question)
        logger.info(f"Detected intent: {intent}")
        metadata_filter = self.intent_detector.build_metadata_filter(intent)
        logger.debug(f"Metadata filter: {metadata_filter}")

        # Step 3: Search vector store
        logger.debug("Searching vector store...")
        retrieved_chunks = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=5,
            metadata_filter=metadata_filter
        )
        logger.info(f"Retrieved {len(retrieved_chunks)} chunks from vector store")

        if retrieved_chunks:
            scores = [chunk.score for chunk in retrieved_chunks]
            logger.debug(f"Similarity scores: {scores}")
            nct_ids = [chunk.chunk.nct_id for chunk in retrieved_chunks]
            logger.debug(f"Retrieved NCT IDs: {nct_ids}")

        # Step 4: Check scope
        logger.debug("Checking if query is in scope...")
        if not self._is_in_scope(question, retrieved_chunks):
            logger.warning("Query determined to be out of scope")
            return QueryResponse(
                answer="I'm sorry, but your question appears to be outside the scope of the indexed data. "
                       "I can only answer questions about Alzheimer's clinical trials. "
                       "Please try asking about trial eligibility, outcomes, treatments, or other aspects "
                       "of Alzheimer's clinical trials.",
                citations=[]
            )
        
        if not retrieved_chunks:
            logger.warning("No chunks retrieved from vector store")
            return QueryResponse(
                answer="I couldn't find any matching clinical trials for your query. "
                       "Please try refining your question or using different keywords. "
                       "You can ask about specific aspects like eligibility criteria, "
                       "treatment interventions, or study outcomes.",
                citations=[]
            )
        
        # Step 5: Build prompt
        logger.debug("Building LLM prompt...")
        prompt = self._build_prompt(question, retrieved_chunks)
        logger.debug(f"Prompt length: {len(prompt)} characters")

        # Step 6: Generate response
        logger.debug(f"Calling LLM ({self.llm_model})...")
        response = self.client.models.generate_content(
            model=self.llm_model,
            contents=prompt,
            config=genai.types.GenerateContentConfig(
                system_instruction=self.SYSTEM_PROMPT,
                temperature=0.7,
                max_output_tokens=3000
            )
        )
        
        answer = response.text or ""
        logger.info(f"LLM response generated: {len(answer)} characters")
        logger.debug(f"LLM response preview: {answer[:200]}...")

        # Step 7: Extract citations
        citations = self._extract_citations(retrieved_chunks)
        logger.info(f"Extracted {len(citations)} citations")

        return QueryResponse(answer=answer, citations=citations)

    def _is_in_scope(self, question: str, retrieved_chunks: list[SearchResult]) -> bool:
        """Check if question is within scope of indexed data."""
        question_lower = question.lower()
        
        has_relevant_keywords = any(
            keyword in question_lower for keyword in self.IN_SCOPE_KEYWORDS
        )
        
        logger.debug(f"Has relevant keywords: {has_relevant_keywords}")

        if has_relevant_keywords:
            return True
        
        if not retrieved_chunks:
            return False
        
        max_score = max(chunk.score for chunk in retrieved_chunks)
        logger.debug(f"Max similarity score: {max_score}, threshold: {self.SIMILARITY_THRESHOLD}")
        return max_score >= self.SIMILARITY_THRESHOLD
    
    def _build_prompt(self, question: str, chunks: list[SearchResult]) -> str:
        """Construct prompt with question and retrieved context."""
        context_parts = []
        
        for i, result in enumerate(chunks, 1):
            chunk = result.chunk
            context_parts.append(
                f"[Source {i}]\n"
                f"Trial ID: {chunk.nct_id}\n"
                f"Section: {chunk.section_type}\n"
                f"Content:\n{chunk.content}\n"
            )
        
        context = "\n---\n".join(context_parts)
        
        return f"""Based on the following clinical trial information, please answer the user's question.

CONTEXT:
{context}

USER QUESTION: {question}

Please provide a comprehensive answer based only on the information in the context above. 
Cite the relevant Trial IDs (NCT numbers) when referencing specific information."""
    
    def _extract_citations(self, chunks: list[SearchResult]) -> list[Citation]:
        """Extract citation information from retrieved chunks."""
        seen_nct_ids: set[str] = set()
        citations: list[Citation] = []
        
        for result in chunks:
            chunk = result.chunk
            nct_id = chunk.nct_id
            
            if nct_id not in seen_nct_ids:
                seen_nct_ids.add(nct_id)
                
                title = chunk.metadata.get("title", "")
                if not title:
                    title = self._extract_title_from_content(chunk.content)
                
                citations.append(Citation(
                    nct_id=nct_id,
                    title=title,
                    section_type=chunk.section_type
                ))
        
        return citations
    
    def _extract_title_from_content(self, content: str) -> str:
        """Extract trial title from chunk content."""
        for line in content.split("\n"):
            if line.startswith("Title:"):
                return line[6:].strip()
        return ""
