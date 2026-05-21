"""Streamlit application for Clinical Trials RAG Assistant."""

import os
import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from embedding_service import EmbeddingService
from intent_detector import IntentDetector
from models import Citation, QueryResponse
from query_engine import QueryEngine
from vector_store import VectorStore


def initialize_components() -> QueryEngine:
    """Initialize RAG pipeline components.
    
    Returns:
        Configured QueryEngine instance.
    """
    embedding_service = EmbeddingService()
    vector_store = VectorStore()
    intent_detector = IntentDetector()
    
    return QueryEngine(
        embedding_service=embedding_service,
        vector_store=vector_store,
        intent_detector=intent_detector,
    )


def render_citations(citations: list[Citation]) -> None:
    """Render citation list with NCT IDs and trial titles.
    
    Args:
        citations: List of Citation objects to display.
    """
    if not citations:
        return
    
    st.markdown("**Sources:**")
    for citation in citations:
        title_display = citation.title if citation.title else "Untitled Trial"
        url = f"https://clinicaltrials.gov/study/{citation.nct_id}"
        st.markdown(
            f"- **{citation.nct_id}**: [{title_display}]({url}) *(Section: {citation.section_type})*",
            unsafe_allow_html=True
        )


def render_response(response: QueryResponse) -> None:
    """Render response with citations in Streamlit.
    
    Args:
        response: QueryResponse containing answer and citations.
    """
    st.markdown(response.answer)
    
    if response.citations:
        st.divider()
        render_citations(response.citations)


def main() -> None:
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Clinical Trials RAG Assistant",
        page_icon="🔬",
        layout="wide",
    )
    
    st.title("🔬 Clinical Trials RAG Assistant")
    st.markdown(
        "Ask questions about Alzheimer's clinical trials. "
        "This assistant uses data from ClinicalTrials.gov."
    )
    
    # Initialize session state for conversation history
    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []
    
    # Initialize query engine (cached to avoid re-initialization)
    if "query_engine" not in st.session_state:
        try:
            st.session_state.query_engine = initialize_components()
        except Exception as e:
            st.error(
                "Failed to initialize the application. Please check your configuration and try again. "
                f"Error: {str(e)}"
            )
            return
    
    # Display conversation history
    for entry in st.session_state.conversation_history:
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant"):
            render_response(entry["response"])
    
    # Text input for user questions
    user_question = st.chat_input("Ask a question about Alzheimer's clinical trials...")
    
    if user_question:
        # Display user message
        with st.chat_message("user"):
            st.markdown(user_question)
        
        # Process query with loading indicator
        with st.chat_message("assistant"):
            with st.spinner("Searching clinical trials..."):
                try:
                    response = st.session_state.query_engine.process_query(user_question)
                    render_response(response)
                    
                    # Add to conversation history
                    st.session_state.conversation_history.append({
                        "question": user_question,
                        "response": response,
                    })
                except Exception as e:
                    error_message = (
                        "I encountered an error while processing your question. "
                        "Please try again or rephrase your question."
                    )
                    st.error(error_message)
                    # Log the actual error for debugging
                    st.session_state.setdefault("errors", []).append(str(e))


if __name__ == "__main__":
    main()
