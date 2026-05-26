"""Configuration settings for the Hybrid RAG system."""

import os
from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # LLM Configuration
    llm_provider: Literal["ollama", "openai", "gemini"] = Field(default="ollama")
    openai_api_key: str = Field(default="")
    google_api_key: str = Field(default="")
    model_name: str = Field(default="llama3")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=500, gt=0)
    
    # PDF Parser Configuration
    pdf_parser: Literal["docling", "pdfplumber"] = Field(default="docling")

    # Vector Store Configuration
    vector_db: Literal["chromadb", "faiss"] = Field(default="chromadb")
    embedding_model: str = Field(default="BAAI/bge-large-en-v1.5")
    chunk_size: int = Field(default=150, gt=0)
    chunk_overlap: int = Field(default=30, ge=0)
    similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    top_k_vector: int = Field(default=10, gt=0)
    
    # Knowledge Graph Configuration
    graph_db: Literal["networkx", "neo4j"] = Field(default="networkx")
    neo4j_uri: str = Field(default="bolt://localhost:7687")
    neo4j_user: str = Field(default="neo4j")
    neo4j_password: str = Field(default="password")
    top_k_graph: int = Field(default=5, gt=0)
    
    # Retrieval Configuration
    fusion_alpha: float = Field(default=0.6, ge=0.0, le=1.0)
    use_reranking: bool = Field(default=False)
    
    # Paths
    data_dir: Path = Field(default=Path("./data"))
    chroma_db_path: Path = Field(default=Path("./storage/chroma_db"))
    graph_db_path: Path = Field(default=Path("./storage/graph_db"))
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Create directories if they don't exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.graph_db_path.parent.mkdir(parents=True, exist_ok=True)
        (self.data_dir / "raw_resumes").mkdir(exist_ok=True)
        (self.data_dir / "processed").mkdir(exist_ok=True)


# Global settings instance
_settings = None


def get_settings() -> Settings:
    """Get or create the global settings instance."""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
