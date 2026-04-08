"""
ALGORITHM SUMMARY:
Unit Testing Protocol for the LanceDB implementation of the `VectorStore` interface.
Validates the Happy Path, Edge Cases, and Error Handling of data ingestion and retrieval 
without requiring an actual physical LanceDB database on the disk, utilizing `unittest.mock`.

TECHNOLOGY QUIRKS:
- Mocking 3rd Party Libraries: We mock the `lancedb` module completely so that the test 
  suite can run in CI/CD environments where the `lancedb` C-bindings might not be installed.
- Dynamic Mock Logic: We must explicitly mock the return values of `table_names()` to 
  properly test the branching logic between creating a new table vs. appending to an existing one.
"""

import pytest
from unittest.mock import MagicMock, patch

from corprag.database.lancedb_store import LanceDBStore

@pytest.fixture
def mock_lancedb():
    """Provides a mocked LanceDB connection and table."""
    with patch('corprag.database.lancedb_store.lancedb') as mock_db:
        mock_connection = MagicMock()
        mock_table = MagicMock()
        
        mock_db.connect.return_value = mock_connection
        mock_connection.create_table.return_value = mock_table
        mock_connection.open_table.return_value = mock_table
        
        # Default state: Simulate an empty database (no tables exist yet)
        mock_connection.table_names.return_value = []
        
        yield mock_db, mock_connection, mock_table

@pytest.fixture
def store(mock_lancedb):
    return LanceDBStore(db_path="/mock/path", table_name="documents")


# --- 1. Happy Path ---
def test_add_documents_happy_path_new_table(store, mock_lancedb):
    """Validates documents trigger table creation when the table does not exist."""
    _, mock_connection, _ = mock_lancedb
    
    docs = [{"id": "1", "text": "Financial Data", "vector": [0.1, 0.2, 0.3]}]
    
    success = store.add_documents(docs)
    
    assert success is True
    # Verify the code branched to create the table
    mock_connection.create_table.assert_called_once_with("documents", data=docs)

def test_add_documents_happy_path_existing_table(store, mock_lancedb):
    """Validates documents are appended via .add() when the table already exists."""
    _, mock_connection, mock_table = mock_lancedb
    
    # Simulate that the table already exists in the database
    mock_connection.table_names.return_value = ["documents"]
    
    docs = [{"id": "1", "text": "Financial Data", "vector": [0.1, 0.2, 0.3]}]
    
    success = store.add_documents(docs)
    
    assert success is True
    # Verify the code branched to open and append
    mock_connection.open_table.assert_called_once_with("documents")
    mock_table.add.assert_called_once_with(docs)


def test_search_happy_path(store, mock_lancedb):
    """Validates vector search returns the correct LanceDB records."""
    _, _, mock_table = mock_lancedb
    
    # Mock the chained response of table.search(vec).limit(2).to_list()
    mock_query = MagicMock()
    mock_table.search.return_value = mock_query
    mock_query.limit.return_value = mock_query
    mock_query.to_list.return_value = [{"id": "1", "text": "Financial Data", "vector": [0.1]}]
    
    results = store.search([0.1, 0.2, 0.3], limit=1)
    
    assert len(results) == 1
    assert results[0]["text"] == "Financial Data"
    mock_table.search.assert_called_once_with([0.1, 0.2, 0.3])


# --- 2. Edge Cases ---
def test_add_documents_empty_list(store, mock_lancedb):
    """Validates the store handles an empty ingestion list gracefully without crashing."""
    _, mock_connection, mock_table = mock_lancedb
    
    success = store.add_documents([])
    
    assert success is False
    mock_connection.create_table.assert_not_called()
    mock_table.add.assert_not_called()

def test_search_empty_vector(store, mock_lancedb):
    """Validates the store rejects invalid empty vectors."""
    _, _, mock_table = mock_lancedb
    
    results = store.search([])
    
    assert results == []
    mock_table.search.assert_not_called()


# --- 3. Error Handling ---
def test_add_documents_database_error(store, mock_lancedb):
    """Validates that a LanceDB internal exception is caught and logged, not propagated."""
    _, mock_connection, mock_table = mock_lancedb
    
    # Ensure it attempts the append logic by making the table exist
    mock_connection.table_names.return_value = ["documents"]
    
    # Simulate a critical disk failure during the add operation
    mock_table.add.side_effect = Exception("Disk Full")
    
    docs = [{"id": "1", "text": "Data", "vector": [0.1]}]
    success = store.add_documents(docs)
    
    # Because we swallow the exception and return False, this should now pass
    assert success is False