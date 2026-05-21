"""Unit tests for EmbeddingService using mocks for OpenAI API."""

import pytest
from unittest.mock import Mock, patch, MagicMock
from src.embedding_service import EmbeddingService


class TestEmbeddingServiceInit:
    """Tests for EmbeddingService initialization."""
    
    @patch('src.embedding_service.OpenAI')
    def test_init_default_model(self, mock_openai_class):
        """Test initialization with default model."""
        service = EmbeddingService()
        
        assert service.model == "text-embedding-3-small"
        mock_openai_class.assert_called_once()
    
    @patch('src.embedding_service.OpenAI')
    def test_init_custom_model(self, mock_openai_class):
        """Test initialization with custom model."""
        service = EmbeddingService(model="text-embedding-3-large")
        
        assert service.model == "text-embedding-3-large"


class TestEmbedText:
    """Tests for embed_text method."""
    
    @patch('src.embedding_service.OpenAI')
    def test_embed_text_returns_embedding(self, mock_openai_class):
        """Test that embed_text returns the embedding vector."""
        # Setup mock
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        
        expected_embedding = [0.1] * 1536
        mock_response = Mock()
        mock_response.data = [Mock(embedding=expected_embedding)]
        mock_client.embeddings.create.return_value = mock_response
        
        service = EmbeddingService()
        result = service.embed_text("Test text")
        
        assert result == expected_embedding
        mock_client.embeddings.create.assert_called_once_with(
            model="text-embedding-3-small",
            input="Test text"
        )
    
    @patch('src.embedding_service.OpenAI')
    def test_embed_text_uses_configured_model(self, mock_openai_class):
        """Test that embed_text uses the configured model."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        
        mock_response = Mock()
        mock_response.data = [Mock(embedding=[0.5] * 1536)]
        mock_client.embeddings.create.return_value = mock_response
        
        service = EmbeddingService(model="text-embedding-3-large")
        service.embed_text("Test text")
        
        mock_client.embeddings.create.assert_called_once_with(
            model="text-embedding-3-large",
            input="Test text"
        )
    
    @patch('src.embedding_service.OpenAI')
    def test_embed_text_with_empty_string(self, mock_openai_class):
        """Test embed_text with empty string."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        
        expected_embedding = [0.0] * 1536
        mock_response = Mock()
        mock_response.data = [Mock(embedding=expected_embedding)]
        mock_client.embeddings.create.return_value = mock_response
        
        service = EmbeddingService()
        result = service.embed_text("")
        
        assert result == expected_embedding


class TestEmbedBatch:
    """Tests for embed_batch method."""
    
    @patch('src.embedding_service.OpenAI')
    def test_embed_batch_empty_list(self, mock_openai_class):
        """Test embed_batch with empty list returns empty list."""
        service = EmbeddingService()
        result = service.embed_batch([])
        
        assert result == []
    
    @patch('src.embedding_service.OpenAI')
    def test_embed_batch_single_text(self, mock_openai_class):
        """Test embed_batch with single text."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        
        expected_embedding = [0.1] * 1536
        mock_response = Mock()
        mock_response.data = [Mock(embedding=expected_embedding)]
        mock_client.embeddings.create.return_value = mock_response
        
        service = EmbeddingService()
        result = service.embed_batch(["Test text"])
        
        assert result == [expected_embedding]
        mock_client.embeddings.create.assert_called_once_with(
            model="text-embedding-3-small",
            input=["Test text"]
        )
    
    @patch('src.embedding_service.OpenAI')
    def test_embed_batch_multiple_texts(self, mock_openai_class):
        """Test embed_batch with multiple texts in single batch."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        
        embeddings = [[0.1] * 1536, [0.2] * 1536, [0.3] * 1536]
        mock_response = Mock()
        mock_response.data = [Mock(embedding=e) for e in embeddings]
        mock_client.embeddings.create.return_value = mock_response
        
        service = EmbeddingService()
        result = service.embed_batch(["Text 1", "Text 2", "Text 3"])
        
        assert result == embeddings
        mock_client.embeddings.create.assert_called_once_with(
            model="text-embedding-3-small",
            input=["Text 1", "Text 2", "Text 3"]
        )
    
    @patch('src.embedding_service.time.sleep')
    @patch('src.embedding_service.OpenAI')
    def test_embed_batch_with_batching(self, mock_openai_class, mock_sleep):
        """Test embed_batch splits into multiple batches with rate limiting."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        
        # Create embeddings for 5 texts
        all_embeddings = [[float(i)] * 1536 for i in range(5)]
        
        # Setup mock to return different embeddings for each batch
        mock_response_1 = Mock()
        mock_response_1.data = [Mock(embedding=all_embeddings[0]), Mock(embedding=all_embeddings[1])]
        
        mock_response_2 = Mock()
        mock_response_2.data = [Mock(embedding=all_embeddings[2]), Mock(embedding=all_embeddings[3])]
        
        mock_response_3 = Mock()
        mock_response_3.data = [Mock(embedding=all_embeddings[4])]
        
        mock_client.embeddings.create.side_effect = [mock_response_1, mock_response_2, mock_response_3]
        
        service = EmbeddingService()
        texts = ["Text 0", "Text 1", "Text 2", "Text 3", "Text 4"]
        result = service.embed_batch(texts, batch_size=2, delay_between_batches=0.1)
        
        assert result == all_embeddings
        assert mock_client.embeddings.create.call_count == 3
        # Sleep should be called between batches (2 times for 3 batches)
        assert mock_sleep.call_count == 2
        mock_sleep.assert_called_with(0.1)
    
    @patch('src.embedding_service.time.sleep')
    @patch('src.embedding_service.OpenAI')
    def test_embed_batch_no_sleep_after_last_batch(self, mock_openai_class, mock_sleep):
        """Test that no sleep occurs after the last batch."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        
        embeddings = [[0.1] * 1536, [0.2] * 1536]
        mock_response = Mock()
        mock_response.data = [Mock(embedding=e) for e in embeddings]
        mock_client.embeddings.create.return_value = mock_response
        
        service = EmbeddingService()
        # Batch size equals number of texts, so only one batch
        service.embed_batch(["Text 1", "Text 2"], batch_size=2)
        
        mock_sleep.assert_not_called()
    
    @patch('src.embedding_service.OpenAI')
    def test_embed_batch_preserves_order(self, mock_openai_class):
        """Test that embed_batch preserves the order of embeddings."""
        mock_client = Mock()
        mock_openai_class.return_value = mock_client
        
        # Create distinct embeddings to verify order
        embeddings = [[float(i) * 0.1] * 1536 for i in range(3)]
        mock_response = Mock()
        mock_response.data = [Mock(embedding=e) for e in embeddings]
        mock_client.embeddings.create.return_value = mock_response
        
        service = EmbeddingService()
        result = service.embed_batch(["First", "Second", "Third"])
        
        # Verify order is preserved
        assert result[0][0] == 0.0
        assert result[1][0] == 0.1
        assert result[2][0] == 0.2
