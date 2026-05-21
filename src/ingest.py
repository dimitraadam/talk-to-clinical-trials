#!/usr/bin/env python3
"""Ingestion script for Clinical Trials RAG Assistant.

This script orchestrates the full ingestion pipeline:
1. Fetch trials from ClinicalTrials.gov API
2. Normalize raw trial data
3. Chunk trials into semantic sections
4. Generate embeddings for chunks
5. Store chunks in vector database

Usage:
    python -m src.ingest [OPTIONS]

Options:
    --collection-name NAME    ChromaDB collection name (default: clinical_trials)
    --condition CONDITION     Condition to search for (default: Alzheimer)
    --country COUNTRY         Country filter (default: France)
    --min-start-year YEAR     Minimum start year (default: 2025)
    --page-size SIZE          API page size (default: 100)
    --dry-run                 Fetch and process but don't store in vector DB
    --verbose                 Enable verbose logging
"""

import argparse
import logging
import sys
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from config import load_config
from models import FetchConfig
from trial_fetcher import TrialFetcher
from normalizer import TrialNormalizer
from chunker import SemanticChunker
from embedding_service import EmbeddingService
from vector_store import VectorStore


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments.
    
    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(
        description="Ingest clinical trials from ClinicalTrials.gov into vector store",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    parser.add_argument(
        "--collection-name",
        type=str,
        default=None,
        help="ChromaDB collection name (default: from config or 'clinical_trials')",
    )
    
    parser.add_argument(
        "--condition",
        type=str,
        default=None,
        help="Condition to search for (default: from config or 'Alzheimer')",
    )
    
    parser.add_argument(
        "--country",
        type=str,
        default=None,
        help="Country filter (optional - omit for no location filter)",
    )
    
    parser.add_argument(
        "--min-start-year",
        type=str,
        default=None,
        help="Minimum start year (default: from config or '2025')",
    )
    
    parser.add_argument(
        "--max-start-year",
        type=str,
        default=None,
        help="Maximum start year (default: from config or '2026')",
    )
    
    parser.add_argument(
        "--page-size",
        type=int,
        default=None,
        help="API page size (default: from config or 100)",
    )
    
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and process trials but don't store in vector database",
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose (DEBUG) logging",
    )
    
    return parser.parse_args()


def run_ingestion(
    collection_name: str,
    fetch_config: FetchConfig,
    embedding_service: EmbeddingService,
    dry_run: bool = False,
) -> dict:
    """Run the full ingestion pipeline.
    
    Args:
        collection_name: Name of the ChromaDB collection.
        fetch_config: Configuration for trial fetching.
        embedding_service: Service for generating embeddings.
        dry_run: If True, don't store in vector database.
        
    Returns:
        Dictionary with ingestion statistics.
    """
    stats = {
        "trials_fetched": 0,
        "trials_normalized": 0,
        "chunks_created": 0,
        "chunks_embedded": 0,
        "chunks_stored": 0,
        "errors": [],
    }
    
    start_time = datetime.now()
    
    # Initialize components
    logger.info("Initializing pipeline components...")
    fetcher = TrialFetcher(config=fetch_config)
    normalizer = TrialNormalizer()
    chunker = SemanticChunker()
    
    if not dry_run:
        vector_store = VectorStore(collection_name=collection_name)
    
    # Step 1: Fetch trials from API
    logger.info(
        f"Fetching trials from ClinicalTrials.gov "
        f"(condition={fetch_config.condition}, "
        f"start_year={fetch_config.min_start_year}-{fetch_config.max_start_year}"
        f"{', country=' + fetch_config.location_country if fetch_config.location_country else ''})..."
    )
    
    try:
        raw_trials = fetcher.fetch_all_trials()
        stats["trials_fetched"] = len(raw_trials)
        logger.info(f"Fetched {len(raw_trials)} trials from API")
    except Exception as e:
        logger.error(f"Failed to fetch trials: {e}")
        stats["errors"].append(f"Fetch error: {e}")
        return stats
    
    if not raw_trials:
        logger.warning("No trials found matching criteria")
        return stats
    
    # Step 2: Normalize trials
    logger.info("Normalizing trial data...")
    normalized_trials = []
    
    for i, raw_trial in enumerate(raw_trials):
        try:
            normalized = normalizer.normalize(raw_trial)
            normalized_trials.append(normalized)
            
            if (i + 1) % 50 == 0:
                logger.info(f"Normalized {i + 1}/{len(raw_trials)} trials")
        except Exception as e:
            nct_id = raw_trial.get("protocolSection", {}).get("identificationModule", {}).get("nctId", "unknown")
            logger.warning(f"Failed to normalize trial {nct_id}: {e}")
            stats["errors"].append(f"Normalize error ({nct_id}): {e}")
    
    stats["trials_normalized"] = len(normalized_trials)
    logger.info(f"Normalized {len(normalized_trials)} trials")
    
    # Step 3: Chunk trials
    logger.info("Chunking trials into semantic sections...")
    all_chunks = []
    
    for trial in normalized_trials:
        try:
            chunks = chunker.chunk_trial(trial)
            all_chunks.extend(chunks)
        except Exception as e:
            logger.warning(f"Failed to chunk trial {trial.nct_id}: {e}")
            stats["errors"].append(f"Chunk error ({trial.nct_id}): {e}")
    
    stats["chunks_created"] = len(all_chunks)
    logger.info(f"Created {len(all_chunks)} chunks from {len(normalized_trials)} trials")
    
    # Step 4: Generate embeddings
    logger.info("Generating embeddings for chunks...")
    chunk_texts = [chunk.content for chunk in all_chunks]
    
    try:
        embeddings = embedding_service.embed_batch(chunk_texts)
        stats["chunks_embedded"] = len(embeddings)
        logger.info(f"Generated {len(embeddings)} embeddings")
    except Exception as e:
        logger.error(f"Failed to generate embeddings: {e}")
        stats["errors"].append(f"Embedding error: {e}")
        return stats
    
    # Step 5: Store in vector database
    if dry_run:
        logger.info("Dry run - skipping vector store insertion")
    else:
        logger.info(f"Storing {len(all_chunks)} chunks in vector store (collection: {collection_name})...")
        
        try:
            vector_store.upsert_chunks(all_chunks, embeddings)
            stats["chunks_stored"] = len(all_chunks)
            logger.info(f"Successfully stored {len(all_chunks)} chunks")
        except Exception as e:
            logger.error(f"Failed to store chunks: {e}")
            stats["errors"].append(f"Storage error: {e}")
            return stats
    
    # Summary
    elapsed = datetime.now() - start_time
    logger.info(f"Ingestion completed in {elapsed.total_seconds():.1f} seconds")
    logger.info(
        f"Summary: {stats['trials_fetched']} fetched, "
        f"{stats['trials_normalized']} normalized, "
        f"{stats['chunks_created']} chunks created, "
        f"{stats['chunks_stored']} stored"
    )
    
    if stats["errors"]:
        logger.warning(f"Encountered {len(stats['errors'])} errors during ingestion")
    
    return stats


def main() -> int:
    """Main entry point for the ingestion script.
    
    Returns:
        Exit code (0 for success, 1 for failure).
    """
    args = parse_args()
    
    # Configure logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Verbose logging enabled")
    
    # Load configuration
    try:
        config = load_config()
        logger.info("Configuration loaded successfully")
    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        return 1
    
    # Build FetchConfig from args and config
    fetch_config = FetchConfig(
        condition=args.condition or config.fetch_condition,
        min_start_year=args.min_start_year or config.fetch_min_start_year,
        max_start_year=args.max_start_year or config.fetch_max_start_year,
        location_country=args.country or config.fetch_location_country,
        page_size=args.page_size or config.fetch_page_size,
        max_retries=config.fetch_max_retries,
        base_delay=config.fetch_base_delay,
    )
    
    collection_name = args.collection_name or config.collection_name
    
    # Initialize embedding service
    try:
        embedding_service = EmbeddingService(model=config.embedding_model)
        logger.info(f"Embedding service initialized (model: {config.embedding_model})")
    except Exception as e:
        logger.error(f"Failed to initialize embedding service: {e}")
        return 1
    
    # Run ingestion
    try:
        stats = run_ingestion(
            collection_name=collection_name,
            fetch_config=fetch_config,
            embedding_service=embedding_service,
            dry_run=args.dry_run,
        )
        
        if stats["errors"]:
            logger.warning("Ingestion completed with errors")
            return 1
        
        return 0
        
    except KeyboardInterrupt:
        logger.info("Ingestion interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Unexpected error during ingestion: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
