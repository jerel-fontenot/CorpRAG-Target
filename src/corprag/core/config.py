"""
ALGORITHM SUMMARY:
Centralized configuration management for the CorpRAG target application.
Instead of hardcoding database paths or model names throughout the application, 
this object acts as a single source of truth, loading from the environment or 
providing sensible defaults for the Oracle Free Tier deployment.

TECHNOLOGY QUIRKS:
- Dataclasses: Utilizes standard Python dataclasses for lightweight, immutable config objects.
"""

from dataclasses import dataclass
import os

@dataclass
class Settings:
    # Database Settings
    lancedb_path: str = os.getenv("LANCEDB_PATH", "./lancedb_data")
    table_name: str = os.getenv("LANCEDB_TABLE", "documents")
    
    # LLM Settings
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    generator_model: str = os.getenv("GENERATOR_MODEL", "llama3.2:3b")
    embedder_model: str = os.getenv("EMBEDDER_MODEL", "nomic-embed-text")
    
settings = Settings()