# src/config.py
"""
Central configuration for the RAG system.
All thresholds, model names, and paths are defined here.
"""

from pydantic_settings import BaseSettings,SettingsConfigDict
from pydantic import Field
from typing import Optional
from pathlib import Path
import os


class EmbeddingConfig(BaseSettings):
    """Configuration for embedding models."""
    model_name: str = "qllama/bge-large-en-v1.5"
    ollama_base_url: str = "http://localhost:11434"
    dimension: int = 1024
    batch_size: int = 64
    normalize: bool = True
    
    
class RerankerConfig(BaseSettings):
    """Configuration for cross-encoder reranking."""
    #model_name: str = "BAAI/bge-reranker-v2-m3"
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2" 
    top_k: int = 5 
    batch_size: int = 32
    

class RetrievalConfig(BaseSettings):
    """Configuration for hybrid retrieval."""
    bm25_weight: float = 0.3
    semantic_weight: float = 0.7
    initial_candidates: int = 10 
    final_top_k: int = 5
    

class ConfidenceConfig(BaseSettings):
    """Thresholds for hallucination prevention."""
    # Calibrated directly against cross-encoder retrieval_score (0.0-1.0)
    min_retrieval_score: float = 0.45  
    min_source_trust: float = 0.5
    freshness_decay_days: int = 365 
    consistency_threshold: float = 0.7  
    citation_required: bool = False
    force_fallback: bool = False
    debug_mode: bool = False
    

class ChunkingConfig(BaseSettings):
    """Configuration for document chunking."""
    chunk_size: int = 1000
    chunk_overlap: int = 150
    min_chunk_size: int = 100
    

class CacheConfig(BaseSettings):
    """Caching configuration."""
    enabled: bool = True
    query_cache_ttl: int = 3600  # 1 hour
    embedding_cache_ttl: int = 86400  # 24 hours
    max_cache_size: int = 10000
    

class LLMConfig(BaseSettings):
    """LLM configuration for local Ollama generation."""

    model_name: str = Field(default="qwen2.5:1.5b-instruct", alias="OLLAMA_MODEL")
    temperature: float = 0.0
    max_tokens: int = 1000

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)
    

class StorageConfig(BaseSettings):
    """Storage paths and database configuration."""
    data_dir: Path = Path("./data")
    vector_db_path: Path = Path("./data/vector_store")
    bm25_index_path: Path = Path("./data/bm25_index")
    document_store_path: Path = Path("./data/documents")
    

class Settings(BaseSettings):
    """Master configuration combining all sub-configs."""
    embedding: EmbeddingConfig = EmbeddingConfig()
    reranker: RerankerConfig = RerankerConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    confidence: ConfidenceConfig = ConfidenceConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    cache: CacheConfig = CacheConfig()
    llm: LLMConfig = LLMConfig()
    storage: StorageConfig = StorageConfig()

    
    # Logging
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"
        env_nested_delimiter = "__"
        extra = "ignore"


# Singleton instance
settings = Settings()


