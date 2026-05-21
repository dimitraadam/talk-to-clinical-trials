"""Intent detection for clinical trial queries."""

from enum import Enum


class QueryIntent(Enum):
    """Enum representing the detected intent of a user query."""
    
    ELIGIBILITY = "eligibility"
    OUTCOMES = "outcomes"
    GENERAL = "general"
    DESCRIPTION = "description"


class IntentDetector:
    """Detects query intent and builds metadata filters for ChromaDB searches."""
    
    # Keywords for eligibility-related queries
    ELIGIBILITY_KEYWORDS = [
        "eligible", "eligibility", "criteria", "inclusion", "exclusion",
        "qualify", "requirements", "who can", "age", "participant",
        "enroll", "enrollment", "can i join", "can i participate"
    ]
    
    # Keywords for outcomes-related queries
    OUTCOMES_KEYWORDS = [
        "outcome", "outcomes", "result", "results", "endpoint", "endpoints",
        "measure", "measures", "efficacy", "effect", "effects", "effectiveness",
        "primary outcome", "secondary outcome", "findings"
    ]
    
    # Keywords for description-related queries
    DESCRIPTION_KEYWORDS = [
        "intervention", "interventions", "treatment", "treatments", "drug",
        "drugs", "procedure", "procedures", "methodology", "protocol",
        "how does", "what is the treatment", "what drug", "therapy"
    ]
    
    def detect_intent(self, query: str) -> QueryIntent:
        """Detect query intent using keyword matching and patterns.
        
        Args:
            query: The user's query string.
            
        Returns:
            The detected QueryIntent.
        """
        query_lower = query.lower()
        
        # Check for eligibility intent
        if self._matches_keywords(query_lower, self.ELIGIBILITY_KEYWORDS):
            return QueryIntent.ELIGIBILITY
        
        # Check for outcomes intent
        if self._matches_keywords(query_lower, self.OUTCOMES_KEYWORDS):
            return QueryIntent.OUTCOMES
        
        # Check for description intent
        if self._matches_keywords(query_lower, self.DESCRIPTION_KEYWORDS):
            return QueryIntent.DESCRIPTION
        
        # Default to general intent
        return QueryIntent.GENERAL
    
    def _matches_keywords(self, query: str, keywords: list[str]) -> bool:
        """Check if query contains any of the given keywords.
        
        Args:
            query: The lowercased query string.
            keywords: List of keywords to match against.
            
        Returns:
            True if any keyword is found in the query.
        """
        return any(keyword in query for keyword in keywords)
    
    def build_metadata_filter(self, intent: QueryIntent) -> dict | None:
        """Build ChromaDB metadata filter based on detected intent.
        
        Args:
            intent: The detected query intent.
            
        Returns:
            A metadata filter dict for ChromaDB, or None for general queries.
        """
        if intent == QueryIntent.GENERAL:
            return None
        
        # Map intent to section_type for filtering
        intent_to_section = {
            QueryIntent.ELIGIBILITY: "eligibility",
            QueryIntent.OUTCOMES: "outcomes",
            QueryIntent.DESCRIPTION: "description",
        }
        
        section_type = intent_to_section.get(intent)
        if section_type:
            return {"section_type": section_type}
        
        return None
