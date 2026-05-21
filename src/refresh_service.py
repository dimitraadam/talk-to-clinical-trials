"""Data refresh service for updating clinical trial data in the vector store."""

import logging
from dataclasses import dataclass

from models import NormalizedTrial
from trial_fetcher import TrialFetcher
from normalizer import TrialNormalizer
from chunker import SemanticChunker
from embedding_service import EmbeddingService
from vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class RefreshResult:
    """Result of a data refresh operation."""
    
    new_trials_count: int
    updated_trials_count: int
    total_trials: int


class RefreshService:
    """Handles incremental updates to the vector store with latest clinical trial data."""

    def __init__(
        self,
        fetcher: TrialFetcher,
        normalizer: TrialNormalizer,
        chunker: SemanticChunker,
        embedding_service: EmbeddingService,
        vector_store: VectorStore,
    ):
        """Initialize refresh service with dependencies.
        
        Args:
            fetcher: TrialFetcher for fetching trials from ClinicalTrials.gov API.
            normalizer: TrialNormalizer for converting raw API responses.
            chunker: SemanticChunker for splitting trials into chunks.
            embedding_service: EmbeddingService for generating embeddings.
            vector_store: VectorStore for storing and retrieving chunks.
        """
        self._fetcher = fetcher
        self._normalizer = normalizer
        self._chunker = chunker
        self._embedding_service = embedding_service
        self._vector_store = vector_store

    def refresh(self) -> RefreshResult:
        """Fetch latest trials and update vector store.
        
        Fetches all trials matching the configured criteria, identifies new
        and updated trials, and upserts their chunks into the vector store.
        
        Returns:
            RefreshResult with counts of new, updated, and total trials.
        """
        logger.info("Starting data refresh...")
        
        # Fetch all trials from API
        raw_trials = self._fetcher.fetch_all_trials()
        logger.info(f"Fetched {len(raw_trials)} trials from API")
        
        # Normalize all trials
        normalized_trials = [
            self._normalizer.normalize(raw_trial)
            for raw_trial in raw_trials
        ]
        
        # Get existing trial IDs from vector store
        existing_ids = self._get_existing_trial_ids()
        logger.info(f"Found {len(existing_ids)} existing trials in vector store")
        
        # Identify new and updated trials
        new_trials, updated_trials = self._identify_changes(normalized_trials, existing_ids)
        logger.info(f"Identified {len(new_trials)} new trials and {len(updated_trials)} updated trials")
        
        # Process new and updated trials
        trials_to_process = new_trials + updated_trials
        
        if trials_to_process:
            self._process_trials(trials_to_process)
        
        return RefreshResult(
            new_trials_count=len(new_trials),
            updated_trials_count=len(updated_trials),
            total_trials=len(normalized_trials),
        )

    def _identify_changes(
        self,
        new_trials: list[NormalizedTrial],
        existing_ids: set[str],
    ) -> tuple[list[NormalizedTrial], list[NormalizedTrial]]:
        """Identify new trials and trials needing updates.
        
        Args:
            new_trials: List of normalized trials from the latest fetch.
            existing_ids: Set of NCT IDs already in the vector store.
            
        Returns:
            Tuple of (new_trials, updated_trials) lists.
        """
        truly_new_trials: list[NormalizedTrial] = []
        updated_trials: list[NormalizedTrial] = []
        
        for trial in new_trials:
            if trial.nct_id not in existing_ids:
                truly_new_trials.append(trial)
            else:
                # Check if trial content has changed
                if self._has_trial_changed(trial):
                    updated_trials.append(trial)
        
        return truly_new_trials, updated_trials

    def _has_trial_changed(self, trial: NormalizedTrial) -> bool:
        """Check if a trial's content has changed compared to stored version.
        
        Compares the trial's overview chunk content with the stored version.
        
        Args:
            trial: The normalized trial to check.
            
        Returns:
            True if the trial content has changed, False otherwise.
        """
        # Get the stored overview chunk for comparison
        stored_chunk = self._vector_store.get_by_chunk_id(f"{trial.nct_id}_overview")
        
        if stored_chunk is None:
            # No stored chunk found, treat as changed
            return True
        
        # Generate new chunks and compare overview content
        new_chunks = self._chunker.chunk_trial(trial)
        new_overview = next(
            (chunk for chunk in new_chunks if chunk.section_type == "overview"),
            None
        )
        
        if new_overview is None:
            return True
        
        # Compare content - if different, trial has changed
        return stored_chunk.content != new_overview.content

    def _get_existing_trial_ids(self) -> set[str]:
        """Get all unique NCT IDs currently in the vector store.
        
        Returns:
            Set of NCT IDs for trials in the vector store.
        """
        # Query all chunks and extract unique NCT IDs
        # We use a dummy embedding and high top_k to get all chunks
        # This is a workaround since ChromaDB doesn't have a direct "get all" method
        
        # First check if the store is empty
        if self._vector_store.count() == 0:
            return set()
        
        # Get all chunk IDs by querying with a zero vector
        # We need to get all unique NCT IDs from the stored chunks
        existing_ids: set[str] = set()
        
        # Query with a neutral embedding to get chunks
        # We'll use multiple queries with different section type filters
        # to ensure we capture all trials
        dummy_embedding = [0.0] * 1536
        
        # Query for overview chunks (each trial has exactly one)
        results = self._vector_store.search(
            query_embedding=dummy_embedding,
            top_k=10000,  # Large number to get all
            metadata_filter={"section_type": "overview"},
        )
        
        for result in results:
            existing_ids.add(result.chunk.nct_id)
        
        return existing_ids

    def _process_trials(self, trials: list[NormalizedTrial]) -> None:
        """Process trials by chunking, embedding, and upserting to vector store.
        
        Args:
            trials: List of normalized trials to process.
        """
        all_chunks = []
        
        # Chunk all trials
        for trial in trials:
            chunks = self._chunker.chunk_trial(trial)
            all_chunks.extend(chunks)
        
        if not all_chunks:
            return
        
        logger.info(f"Processing {len(all_chunks)} chunks for {len(trials)} trials")
        
        # Generate embeddings for all chunks
        chunk_contents = [chunk.content for chunk in all_chunks]
        embeddings = self._embedding_service.embed_batch(chunk_contents)
        
        # Upsert chunks to vector store (idempotent update)
        self._vector_store.upsert_chunks(all_chunks, embeddings)
        
        logger.info(f"Successfully upserted {len(all_chunks)} chunks to vector store")
