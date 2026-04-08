"""
ALGORITHM SUMMARY:
Defines the Abstract Base Classes (ABCs) for the CorpRAG architecture.
By programming to these interfaces, we completely decouple the RAG orchestration logic 
from the underlying technologies (LanceDB, Ollama, Local Filesystem). 

TECHNOLOGY QUIRKS:
- ABC Module: We use Python's built-in `abc` module to enforce the contracts. Any class 
  inheriting from these interfaces must implement the decorated methods, or Python will 
  throw a TypeError upon instantiation.
"""

import abc
from typing import List, Dict, Any

class VectorStore(abc.ABC):
    """Contract for the vector database (e.g., LanceDB, Qdrant)."""
    
    @abc.abstractmethod
    def add_documents(self, documents: List[Dict[str, Any]]) -> bool:
        """Ingests a list of documents (with text and vector embeddings) into the store."""
        pass

    @abc.abstractmethod
    def search(self, query_embedding: List[float], limit: int = 2) -> List[Dict[str, Any]]:
        """Searches the database for the closest semantic matches to the embedding."""
        pass

class LLMEngine(abc.ABC):
    """Contract for the Large Language Model inference engine (e.g., Ollama, OpenAI)."""
    
    @abc.abstractmethod
    def get_embedding(self, text: str) -> List[float]:
        """Converts raw text into a mathematical vector representation."""
        pass

    @abc.abstractmethod
    def generate(self, prompt: str) -> str:
        """Generates a text response based on the provided prompt context."""
        pass

class DocumentIngestor(abc.ABC):
    """Contract for reading and parsing raw files from the disk."""
    
    @abc.abstractmethod
    def load_directory(self, path: str) -> List[Dict[str, str]]:
        """Reads files from a directory and returns a list of dictionaries containing 'text' and 'id'."""
        pass