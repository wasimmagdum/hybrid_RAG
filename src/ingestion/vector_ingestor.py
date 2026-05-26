"""Vector store ingestion using ChromaDB."""

import logging
from pathlib import Path
from typing import List, Optional
import uuid

import os
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

try:
    import chromadb
except ImportError:
    raise ImportError("Please install: pip install chromadb")

from src.models.entities import ResumeChunk
from src.utils.embeddings import EmbeddingGenerator
from config.settings import get_settings

logger = logging.getLogger(__name__)


class VectorIngestor:
    """Ingest resume chunks into ChromaDB vector store."""
    
    def __init__(
        self,
        persist_directory: Optional[Path] = None,
        collection_name: str = "resumes"
    ):
        """
        Initialize vector ingestor.
        
        Args:
            persist_directory: Directory to persist ChromaDB
            collection_name: Name of the collection
        """
        settings = get_settings()
        
        if persist_directory is None:
            persist_directory = settings.chroma_db_path
        
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        
        self.collection_name = collection_name
        
        # Initialize ChromaDB client
        logger.info(f"Initializing ChromaDB at: {self.persist_directory}")
        self.client = chromadb.PersistentClient(
            path=str(self.persist_directory)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        # Initialize embedding generator
        self.embedding_generator = EmbeddingGenerator(
            model_name=settings.embedding_model
        )
        
        logger.info(f"Vector store initialized. Collection: {self.collection_name}")
    
    def ingest_chunks(self, chunks: List[ResumeChunk]) -> int:
        """
        Ingest resume chunks into vector store.
        
        Args:
            chunks: List of ResumeChunk objects
            
        Returns:
            Number of chunks ingested
        """
        if not chunks:
            logger.warning("No chunks to ingest")
            return 0

        logger.info(f"Ingesting {len(chunks)} chunks into vector store")

        # Delete existing chunks for each resume_id before re-adding
        # so that re-ingesting a resume never creates duplicates.
        seen_resume_ids = set()
        for chunk in chunks:
            if chunk.resume_id and chunk.resume_id not in seen_resume_ids:
                seen_resume_ids.add(chunk.resume_id)
                deleted = self.delete_by_resume_id(chunk.resume_id)
                if deleted:
                    logger.info(f"Removed {deleted} stale chunks for resume_id={chunk.resume_id}")

        # Prepare data for ChromaDB
        ids = []
        documents = []
        metadatas = []
        embeddings_list = []

        # Generate embeddings in batch
        texts = [chunk.text for chunk in chunks]
        logger.info(f"Generating embeddings for {len(texts)} chunks …")
        embeddings = self.embedding_generator.generate_embeddings(
            texts,
            batch_size=32,
            show_progress=True
        )
        logger.info(f"Embeddings generated (dim={embeddings.shape[1] if hasattr(embeddings, 'shape') else 'unknown'})")

        for i, chunk in enumerate(chunks):
            ids.append(chunk.chunk_id)
            documents.append(chunk.text)

            # Build metadata — ChromaDB only accepts str/int/float/bool, never None
            raw_meta = {
                "resume_id":      chunk.resume_id or "",
                "candidate_name": chunk.candidate_name or "",
                "section":        chunk.section or "",
                "chunk_index":    chunk.chunk_index,
                **chunk.metadata,
            }
            # Sanitize: replace None with type-appropriate defaults
            sanitized: dict = {}
            for k, v in raw_meta.items():
                if v is None:
                    sanitized[k] = ""
                elif isinstance(v, (str, int, float, bool)):
                    sanitized[k] = v
                else:
                    sanitized[k] = str(v)
            metadatas.append(sanitized)
            embeddings_list.append(embeddings[i].tolist())

        # Add to ChromaDB in one batch
        try:
            self.collection.add(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings_list,
            )
            logger.info(f"✓ ChromaDB: added {len(chunks)} chunks "
                        f"(total in collection: {self.collection.count()})")
            return len(chunks)
        except Exception as e:
            logger.error(f"Error adding chunks to ChromaDB: {e}", exc_info=True)
            raise
    
    def query(
        self,
        query_text: str,
        n_results: int = 10,
        where: Optional[dict] = None,
        where_document: Optional[dict] = None
    ) -> dict:
        """
        Query the vector store.
        
        Args:
            query_text: Query string
            n_results: Number of results to return
            where: Metadata filter
            where_document: Document content filter
            
        Returns:
            Query results
        """
        # Generate query embedding
        query_embedding = self.embedding_generator.generate_embedding(query_text)
        
        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_results,
            where=where,
            where_document=where_document
        )
        
        return results
    
    def delete_by_resume_id(self, resume_id: str) -> int:
        """
        Delete all chunks for a specific resume.
        
        Args:
            resume_id: Resume identifier
            
        Returns:
            Number of chunks deleted
        """
        try:
            # Get all chunks for this resume
            results = self.collection.get(
                where={"resume_id": resume_id}
            )
            
            if results['ids']:
                self.collection.delete(ids=results['ids'])
                logger.info(f"Deleted {len(results['ids'])} chunks for resume: {resume_id}")
                return len(results['ids'])
            
            logger.info(f"No chunks found for resume: {resume_id}")
            return 0
        except Exception as e:
            logger.error(f"Error deleting chunks: {e}")
            raise
    
    def get_collection_stats(self) -> dict:
        """Get statistics about the collection."""
        count = self.collection.count()
        
        return {
            "collection_name": self.collection_name,
            "total_chunks": count,
            "embedding_dimension": self.embedding_generator.embedding_dim
        }
    
    def reset_collection(self):
        """Delete and recreate the collection (use with caution!)."""
        logger.warning(f"Resetting collection: {self.collection_name}")
        self.client.delete_collection(name=self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        logger.info("Collection reset complete")
