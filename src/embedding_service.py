"""Embedding service for generating vector embeddings using Google Gemini."""

import os
import time
from google import genai


class EmbeddingService:
    """Service for generating vector embeddings using Google's Gemini embedding models."""
    
    # Rate limiting configuration
    DEFAULT_BATCH_SIZE = 100
    DEFAULT_DELAY_BETWEEN_BATCHES = 1.0  # seconds
    
    def __init__(self, model: str = "gemini-embedding-001"):
        """Initialize the embedding service with Gemini client.
        
        Args:
            model: The Gemini embedding model to use. Defaults to gemini-embedding-001.
        """
        self.model = model
        api_key = os.environ.get("GOOGLE_API_KEY")
        self.client = genai.Client(api_key=api_key)
    
    def embed_text(self, text: str) -> list[float]:
        """Generate embedding for a single text.
        
        Args:
            text: The text to embed.
            
        Returns:
            A list of floats representing the embedding vector (dimensions).
        """
        result = self.client.models.embed_content(
            model=self.model,
            contents=text
        )
        return result.embeddings[0].values
    
    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = DEFAULT_BATCH_SIZE,
        delay_between_batches: float = DEFAULT_DELAY_BETWEEN_BATCHES
    ) -> list[list[float]]:
        """Generate embeddings for multiple texts with rate limiting.
        
        Args:
            texts: List of texts to embed.
            batch_size: Maximum number of texts to embed in a single API call.
            delay_between_batches: Delay in seconds between batch API calls.
            
        Returns:
            A list of embedding vectors, one for each input text.
        """
        if not texts:
            return []
        
        all_embeddings: list[list[float]] = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            result = self.client.models.embed_content(
                model=self.model,
                contents=batch
            )
            
            batch_embeddings = [emb.values for emb in result.embeddings]
            all_embeddings.extend(batch_embeddings)
            
            # Apply rate limiting delay between batches
            if i + batch_size < len(texts):
                time.sleep(delay_between_batches)
        
        return all_embeddings
