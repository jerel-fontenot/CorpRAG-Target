"""
ALGORITHM SUMMARY:
Implementation of the `VectorStore` interface using LanceDB.
1. Connects to the local LanceDB instance on the disk.
2. `add_documents`: Takes parsed text and vector embeddings and writes them to the persistent 
   database, creating the table if it does not exist.
3. `search`: Executes a semantic vector search using LanceDB's highly optimized Rust/Arrow core.

TECHNOLOGY QUIRKS:
- Zero-Copy Disk Reads: LanceDB uses the Lance columnar format (via PyArrow) which reads 
  directly from the disk rather than loading vectors into RAM. This is critical for preventing 
  OOM crashes on Oracle ARM instances.
- Schema Inference: LanceDB automatically infers the PyArrow schema from the first dictionary 
  passed into `add_documents`.
"""

import logging
import lancedb
from typing import List, Dict, Any

from corprag.core.interfaces import VectorStore
from corprag.core.config import settings
from corprag.core.log_manager import LogManager  # Ensures TRACE exists

logger = logging.getLogger("corprag.lancedb")

class LanceDBStore(VectorStore):
    """Concrete LanceDB implementation of the VectorStore contract."""

    def __init__(self, db_path: str = settings.lancedb_path, table_name: str = settings.table_name):
        self.db_path = db_path
        self.table_name = table_name
        self._db = lancedb.connect(self.db_path)
        logger.trace(f"Initialized LanceDBStore connection at {self.db_path}")

    def add_documents(self, documents: List[Dict[str, Any]]) -> bool:
        """Ingests a list of dictionary documents into LanceDB."""
        if not documents:
            logger.warning("Attempted to add empty document list to VectorStore.")
            return False

        logger.trace(f"Attempting to ingest {len(documents)} documents into '{self.table_name}' table.")
        try:
            # Check if table exists. If not, create it; otherwise, append to it.
            if self.table_name in self._db.table_names():
                table = self._db.open_table(self.table_name)
                table.add(documents)
                logger.trace("Successfully appended documents to existing table.")
            else:
                self._db.create_table(self.table_name, data=documents)
                logger.trace("Successfully created new table and added documents.")
            return True
            
        except Exception as e:
            logger.error(f"LanceDB ingestion failed: {e}")
            return False

    def search(self, query_embedding: List[float], limit: int = 2) -> List[Dict[str, Any]]:
        """Executes a semantic vector search returning the closest matches."""
        if not query_embedding:
            logger.warning("Attempted vector search with an empty embedding list.")
            return []

        logger.trace(f"Executing semantic search for vector. Limit={limit}")
        try:
            table = self._db.open_table(self.table_name)
            
            # Chain the LanceDB query: search -> limit -> convert to Python list
            results = table.search(query_embedding).limit(limit).to_list()
            logger.trace(f"Search successfully retrieved {len(results)} context matches.")
            return results
            
        except Exception as e:
            logger.error(f"LanceDB search failed: {e}")
            return []