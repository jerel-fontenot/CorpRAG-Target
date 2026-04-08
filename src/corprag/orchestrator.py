"""
ALGORITHM SUMMARY:
The core compositional brain of the target architecture.
It receives the abstract VectorStore and LLMEngine via dependency injection.
- Retrieval-Augmented Generation (`process_query`): Embeds a query, searches the VectorStore, 
  and passes the augmented context to the LLMEngine for generation.
- Data Ingestion (`ingest_text`): Takes raw text from an external source, passes it to the 
  LLMEngine for vector embedding, and stores the resulting document payload in the VectorStore.

TECHNOLOGY QUIRKS:
- Dependency Injection: By accepting interfaces in the constructor, this class contains 
  ZERO knowledge of LanceDB or Ollama, making it infinitely testable and extensible.
"""

import logging
import uuid
from typing import List

from corprag.core.interfaces import VectorStore, LLMEngine

logger = logging.getLogger("corprag.orchestrator")

class RAGOrchestrator:
    """Manages the complete Ingest -> Retrieve -> Generate RAG cycle."""

    def __init__(self, store: VectorStore, engine: LLMEngine):
        self.store = store
        self.engine = engine
        logger.trace("RAGOrchestrator initialized via Dependency Injection.")

    def process_query(self, query: str) -> str:
        """Executes the complete Retrieval-Augmented Generation cycle."""
        
        # 1. Edge Case: Empty Query Validation
        clean_query = query.strip()
        if not clean_query:
            logger.warning("Rejected empty query attempt.")
            return "Error: Empty query provided."

        try:
            logger.trace("Step 1: Embedding the user query...")
            query_vector = self.engine.get_embedding(clean_query)

            logger.trace("Step 2: Searching the VectorStore for relevant context...")
            search_results = self.store.search(query_vector, limit=2)

            # Compile the retrieved documents into a single context string
            context_string = "\n".join([doc.get("text", "") for doc in search_results])
            logger.trace(f"Context retrieval complete. Compiled {len(search_results)} documents.")

            logger.trace("Step 3: Constructing augmented prompt and triggering generation...")
            augmented_prompt = (
                f"Context: {context_string}\n\n"
                f"Question: {clean_query}\n"
                f"Answer:"
            )
            
            response = self.engine.generate(augmented_prompt)
            logger.trace("Generation cycle complete.")
            
            return response

        except Exception as e:
            error_msg = f"Error processing query: {e}"
            logger.error(error_msg)
            return error_msg

    def ingest_text(self, filename: str, text: str) -> bool:
        """Embeds and ingests a raw string payload into the VectorStore."""
        clean_text = text.strip()
        if not clean_text:
            logger.warning(f"Attempted to ingest empty text for file: {filename}")
            return False

        try:
            logger.trace(f"Ingestion Step 1: Requesting embedding for file '{filename}'.")
            text_vector = self.engine.get_embedding(clean_text)

            logger.trace("Ingestion Step 2: Packaging document dictionary for VectorStore.")
            document = {
                "id": str(uuid.uuid4()),  # Generate unique ID for LanceDB record
                "filename": filename,
                "text": clean_text,
                "vector": text_vector
            }

            logger.trace("Ingestion Step 3: Pushing document to VectorStore.")
            success = self.store.add_documents([document])
            
            if success:
                logger.trace(f"Successfully ingested file: {filename}")
            return success

        except Exception as e:
            logger.error(f"Failed to ingest text for file '{filename}': {e}")
            return False