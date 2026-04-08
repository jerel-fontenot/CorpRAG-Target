"""
ALGORITHM SUMMARY:
Implementation of the `LLMEngine` interface utilizing the local Ollama service.
1. `get_embedding`: Submits a raw string to the Ollama embedding model (nomic-embed-text) 
   and returns the mathematical vector representation.
2. `generate`: Submits the final context-augmented prompt to the generative model 
   (llama3.2:3b) and returns the string response.

TECHNOLOGY QUIRKS:
- Library vs API: Uses the official `ollama` Python client. Since the target Ollama 
  server runs as a separate OS process, network connectivity errors are explicitly caught.
"""

import logging
import ollama
from typing import List

from corprag.core.interfaces import LLMEngine
from corprag.core.config import settings
from corprag.core.log_manager import LogManager

logger = logging.getLogger("corprag.ollama")

class OllamaEngine(LLMEngine):
    """Concrete Ollama implementation of the LLMEngine contract."""

    def __init__(self, 
                 host: str = settings.ollama_host, 
                 embed_model: str = settings.embedder_model, 
                 gen_model: str = settings.generator_model):
        
        self.client = ollama.Client(host=host)
        self.embed_model = embed_model
        self.gen_model = gen_model
        logger.trace(f"Initialized OllamaEngine targeting {host}")

    def get_embedding(self, text: str) -> List[float]:
        """Converts text into an embedding vector."""
        logger.trace(f"Requesting embedding from model '{self.embed_model}' for text length: {len(text)}")
        try:
            response = self.client.embeddings(model=self.embed_model, prompt=text)
            return response.get("embedding", [])
        except Exception as e:
            logger.error(f"Ollama Embedding API failed: {e}")
            raise ConnectionError(f"Embedding failure: {e}")

    def generate(self, prompt: str) -> str:
        """Generates a text response based on the prompt."""
        logger.trace(f"Requesting generation from model '{self.gen_model}'. Prompt length: {len(prompt)}")
        try:
            response = self.client.generate(model=self.gen_model, prompt=prompt)
            return response.get("response", "")
        except Exception as e:
            logger.error(f"Ollama Generation API failed: {e}")
            raise ConnectionError(f"Generation failure: {e}")