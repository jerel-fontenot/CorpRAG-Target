"""
ALGORITHM SUMMARY:
Unit Testing Protocol for the CorpRAG FastAPI interface.
Validates the routing, parameter validation, and HTTP response codes of the API endpoints.
1. Tests `POST /upload` for ingesting files via multipart/form-data.
2. Tests `POST /api/chat` for handling JSON generation requests.

TECHNOLOGY QUIRKS:
- FastAPI Dependency Overrides: FastAPI allows us to intercept the dependency graph at 
  runtime. We use `app.dependency_overrides` to swap the real RAGOrchestrator with a 
  `MagicMock`, allowing us to test the HTTP routing logic in complete isolation from 
  LanceDB and Ollama.
- TestClient: Uses Starlette's `TestClient` to make simulated HTTP requests directly 
  against the ASGI app, bypassing the need to actually bind to a localhost port.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

# We import the FastAPI app and its dependency getter (which we are about to write)
from corprag.main import app, get_orchestrator
from corprag.orchestrator import RAGOrchestrator

# --- Mock Setup & Dependency Injection ---
@pytest.fixture
def mock_orchestrator():
    """Creates a pure mock of the RAGOrchestrator."""
    mock = MagicMock(spec=RAGOrchestrator)
    # Assume we will add an `ingest_text` method to the Orchestrator for the API to use
    mock.ingest_text.return_value = True 
    mock.process_query.return_value = "This is a mocked LLM response."
    return mock

@pytest.fixture
def client(mock_orchestrator):
    """Yields a TestClient with the orchestrator dependency overridden."""
    app.dependency_overrides[get_orchestrator] = lambda: mock_orchestrator
    with TestClient(app) as c:
        yield c
    # Clean up the override after the test
    app.dependency_overrides.clear()


# ==========================================
# Tests: POST /api/chat (Generation Endpoint)
# ==========================================

# --- 1. Happy Path ---
def test_chat_happy_path(client, mock_orchestrator):
    """Validates successful query processing and standard JSON response."""
    payload = {"query": "What were the Q3 earnings?"}
    response = client.post("/api/chat", json=payload)
    
    assert response.status_code == 200
    assert response.json()["answer"] == "This is a mocked LLM response."
    mock_orchestrator.process_query.assert_called_once_with("What were the Q3 earnings?")

# --- 2. Edge Cases ---
def test_chat_empty_query(client, mock_orchestrator):
    """Validates the API gracefully handles an empty query string."""
    mock_orchestrator.process_query.return_value = "Error: Empty query provided."
    
    payload = {"query": "   "}
    response = client.post("/api/chat", json=payload)
    
    # Still returns 200 OK, but with an error message in the body (standard chatbot behavior)
    assert response.status_code == 200
    assert "Error:" in response.json()["answer"]

def test_chat_missing_field(client, mock_orchestrator):
    """Validates Pydantic catches missing required JSON fields."""
    payload = {"wrong_key": "What were the Q3 earnings?"}
    response = client.post("/api/chat", json=payload)
    
    # FastAPI's Pydantic validation should automatically throw a 422 Unprocessable Entity
    assert response.status_code == 422
    mock_orchestrator.process_query.assert_not_called()

# --- 3. Error Handling ---
def test_chat_internal_error(client, mock_orchestrator):
    """Validates that unhandled orchestrator exceptions return a 500 error."""
    mock_orchestrator.process_query.side_effect = Exception("Ollama disconnected mid-stream.")
    
    payload = {"query": "Summarize Q3."}
    response = client.post("/api/chat", json=payload)
    
    assert response.status_code == 500
    assert "Internal Server Error" in response.json()["detail"]


# ==========================================
# Tests: POST /upload (Ingestion Endpoint)
# ==========================================

# --- 1. Happy Path ---
def test_upload_happy_path(client, mock_orchestrator):
    """Validates successful file upload and text extraction."""
    # Simulate a standard multipart/form-data file upload
    file_content = b"This is a fake Q3 financial report payload."
    files = {"file": ("q3_report.txt", file_content, "text/plain")}
    
    response = client.post("/upload", files=files)
    
    assert response.status_code == 200
    assert response.json()["filename"] == "q3_report.txt"
    assert response.json()["status"] == "successfully ingested"
    
    # Verify the API extracted the text and passed it to the orchestrator
    mock_orchestrator.ingest_text.assert_called_once_with(
        filename="q3_report.txt", 
        text="This is a fake Q3 financial report payload."
    )

# --- 2. Edge Cases ---
def test_upload_empty_file(client, mock_orchestrator):
    """Validates the API rejects 0-byte file uploads."""
    files = {"file": ("empty.txt", b"", "text/plain")}
    
    response = client.post("/upload", files=files)
    
    assert response.status_code == 400
    assert "Empty file" in response.json()["detail"]
    mock_orchestrator.ingest_text.assert_not_called()

# --- 3. Error Handling ---
def test_upload_ingestion_failure(client, mock_orchestrator):
    """Validates graceful failure if the orchestrator fails to embed/save the text."""
    mock_orchestrator.ingest_text.return_value = False
    
    files = {"file": ("bad_data.txt", b"Some data", "text/plain")}
    response = client.post("/upload", files=files)
    
    assert response.status_code == 500
    assert "Failed to ingest" in response.json()["detail"]