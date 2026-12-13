"""Configuration management for GENBA."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PACKAGE_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM Configuration
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama API base URL",
    )
    openai_api_key: Optional[str] = Field(
        default=None,
        description="OpenAI API key",
    )
    openai_base_url: Optional[str] = Field(
        default=None,
        description="OpenAI-compatible base URL (for vLLM, llama.cpp, etc.)",
    )
    default_model: str = Field(
        default="qwen2.5:3b",
        description="Default model name",
    )
    embedding_model: str = Field(
        default="intfloat/multilingual-e5-base",
        description="Embedding model name for multilingual search",
    )

    # Server
    host: str = Field(default="127.0.0.1", description="Server host")
    port: int = Field(default=8003, description="Server port")
    debug: bool = Field(default=True, description="Debug mode")
    log_level: str = Field(default="INFO", description="Logging level")

    # Retrieval
    top_k: int = Field(default=10, description="Top K results for retrieval")
    rrf_k: int = Field(default=60, description="RRF constant for hybrid search")
    semantic_weight: float = Field(default=0.6, description="Semantic search weight")
    keyword_weight: float = Field(default=0.4, description="Keyword search weight")
    reranker_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
        description="Cross-encoder reranker model name",
    )

    # Pipeline
    max_iterations: int = Field(default=3, description="Max pipeline iterations")
    temperature: float = Field(default=0.0, description="LLM temperature")
    seed: int = Field(default=42, description="Random seed for determinism")
    keep_alive: int = Field(
        default=0, description="Ollama keep_alive (0 = unload after each request)"
    )

    # Offline Mode (for testing)
    offline_mode: bool = Field(default=False, description="Offline mode for testing")
    fixtures_path: str = Field(
        default=str(PACKAGE_ROOT / "tests" / "fixtures" / "llm_responses"),
        description="Path to LLM response fixtures",
    )

    # Japanese NLP
    japanese_tokenizer: str = Field(
        default="sudachipy",
        description="Japanese tokenizer: sudachipy or regex",
    )
    dictionary_dir: str = Field(
        default=str(PACKAGE_ROOT / "dictionary"),
        description="Path to sudachi dictionary resources",
    )

    # Document Processing
    chunk_size: int = Field(default=512, description="Chunk size in tokens")
    chunk_overlap: int = Field(default=50, description="Chunk overlap in tokens")
    max_document_size: int = Field(
        default=52428800, description="Max document size in bytes"
    )

    # Supported MIME types for ingestion
    supported_mime_types: list[str] = Field(
        default=[
            "application/pdf",
            "text/csv",
            "application/vnd.ms-excel",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "text/plain",
        ],
        description="Supported MIME types for document ingestion",
    )

    # Access Control Roles
    allowed_roles: list[str] = Field(
        default=["operator", "technician", "administrator"],
        description="Allowed user roles for access control",
    )

    # Document statuses
    document_statuses: list[str] = Field(
        default=["draft", "published", "archived"],
        description="Document status values",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# For backward compatibility
settings = get_settings()
