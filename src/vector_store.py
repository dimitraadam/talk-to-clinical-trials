"""Vector store for clinical trial chunks using ChromaDB."""

import chromadb
from chromadb.config import Settings
from pathlib import Path

from models import TrialChunk, SearchResult

# Default path for persistent ChromaDB storage (alongside this source file)
DEFAULT_CHROMA_PATH = str(Path(__file__).resolve().parent / "chroma_db")


class VectorStore:
    """Manages storage and retrieval of embedded chunks using ChromaDB."""

    def __init__(
        self,
        collection_name: str = "clinical_trials",
        client: chromadb.ClientAPI | None = None,
        persist_path: str = DEFAULT_CHROMA_PATH,
    ):
        """Initialize ChromaDB collection.
        
        Args:
            collection_name: Name of the ChromaDB collection.
            client: Optional ChromaDB client. If not provided, creates a persistent client.
            persist_path: Directory path for persistent storage. Only used when
                          client is not provided. Defaults to './chroma_db'.
        """
        if client is None:
            # PersistentClient saves to disk so data survives between ingest and app runs.
            # Pass client=chromadb.Client() in tests to use a fast in-memory store instead.
            self._client = chromadb.PersistentClient(
                path=persist_path,
                settings=Settings(anonymized_telemetry=False),
            )
        else:
            self._client = client
        
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(
        self,
        chunks: list[TrialChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Add chunks with embeddings to the store.
        
        Args:
            chunks: List of trial chunks to store.
            embeddings: List of embedding vectors corresponding to each chunk.
        """
        if not chunks:
            return
        
        self._collection.add(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.content for chunk in chunks],
            embeddings=embeddings,
            metadatas=[chunk.metadata for chunk in chunks],
        )

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[SearchResult]:
        """Search for similar chunks with optional metadata filtering.
        
        Args:
            query_embedding: The embedding vector of the query.
            top_k: Maximum number of results to return.
            metadata_filter: Optional filter dict for metadata fields.
                Supports filtering by section_type, phase, status.
        
        Returns:
            List of SearchResult ordered by descending similarity score.
        """
        where_filter = self._build_where_filter(metadata_filter)
        
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )
        
        search_results = []
        
        if results["ids"] and results["ids"][0]:
            ids = results["ids"][0]
            documents = results["documents"][0] if results["documents"] else []
            metadatas = results["metadatas"][0] if results["metadatas"] else []
            distances = results["distances"][0] if results["distances"] else []
            
            for i, chunk_id in enumerate(ids):
                # ChromaDB returns cosine distance, convert to similarity score
                # Cosine distance = 1 - cosine similarity, so similarity = 1 - distance
                distance = distances[i] if i < len(distances) else 0.0
                score = 1.0 - distance
                
                metadata = metadatas[i] if i < len(metadatas) else {}
                content = documents[i] if i < len(documents) else ""
                
                chunk = TrialChunk(
                    chunk_id=chunk_id,
                    nct_id=metadata.get("nct_id", ""),
                    section_type=metadata.get("section_type", "overview"),
                    content=content,
                    metadata=metadata,
                )
                
                search_results.append(SearchResult(chunk=chunk, score=score))
        
        # Sort by descending similarity score
        search_results.sort(key=lambda r: r.score, reverse=True)
        
        return search_results

    def _build_where_filter(self, metadata_filter: dict | None) -> dict | None:
        """Build ChromaDB where filter from metadata filter dict.
        
        Args:
            metadata_filter: Dict with optional keys: section_type, phase, status.
        
        Returns:
            ChromaDB-compatible where filter or None.
        """
        if not metadata_filter:
            return None
        
        conditions = []
        
        if "section_type" in metadata_filter:
            conditions.append({"section_type": {"$eq": metadata_filter["section_type"]}})
        
        if "phase" in metadata_filter:
            conditions.append({"phase": {"$eq": metadata_filter["phase"]}})
        
        if "status" in metadata_filter:
            conditions.append({"status": {"$eq": metadata_filter["status"]}})
        
        if not conditions:
            return None
        
        if len(conditions) == 1:
            return conditions[0]
        
        return {"$and": conditions}

    def upsert_chunks(
        self,
        chunks: list[TrialChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Update existing chunks or insert new ones based on chunk_id.
        
        Args:
            chunks: List of trial chunks to upsert.
            embeddings: List of embedding vectors corresponding to each chunk.
        """
        if not chunks:
            return
        
        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.content for chunk in chunks],
            embeddings=embeddings,
            metadatas=[chunk.metadata for chunk in chunks],
        )

    def delete_by_nct_id(self, nct_id: str) -> None:
        """Delete all chunks for a specific trial.
        
        Args:
            nct_id: The NCT ID of the trial whose chunks should be deleted.
        """
        self._collection.delete(
            where={"nct_id": {"$eq": nct_id}}
        )

    def get_by_chunk_id(self, chunk_id: str) -> TrialChunk | None:
        """Retrieve a chunk by its ID.
        
        Args:
            chunk_id: The unique identifier of the chunk.
        
        Returns:
            The TrialChunk if found, None otherwise.
        """
        results = self._collection.get(
            ids=[chunk_id],
            include=["documents", "metadatas"],
        )
        
        if not results["ids"]:
            return None
        
        metadata = results["metadatas"][0] if results["metadatas"] else {}
        content = results["documents"][0] if results["documents"] else ""
        
        return TrialChunk(
            chunk_id=chunk_id,
            nct_id=metadata.get("nct_id", ""),
            section_type=metadata.get("section_type", "overview"),
            content=content,
            metadata=metadata,
        )

    def count(self) -> int:
        """Return the number of chunks in the store."""
        return self._collection.count()
