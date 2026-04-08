"""
ALGORITHM SUMMARY:
Unit Testing Protocol for the `RAGOrchestrator`. 
Because the Orchestrator is purely compositional (it orchestrates the LLMEngine and VectorStore), 
we pass highly controlled mock objects into its constructor. This allows us to perfectly isolate 
the Ingest -> Retrieve -> Generate logic without touching Ollama or the disk.

TECHNOLOGY QUIRKS:
- Dependency Injection: By injecting the `engine` and `store` into the Orchestrator, we 
  trivially achieve 100% test coverage without complex patching algorithms.
"""

import pytest
from unittest.mock import MagicMock

# We import the implementation we are *about* to write
from corprag.orchestrator import RAGOrchestrator
from corprag.core.interfaces import VectorStore, LLMEngine

@pytest.fixture
def mock_store():
    return MagicMock(spec=VectorStore)

@pytest.fixture
def mock_engine():
    return MagicMock(spec=LLMEngine)

@pytest.fixture
def orchestrator(mock_store, mock_engine):
    return RAGOrchestrator(store=mock_store, engine=mock_engine)


# --- 1. Happy Path ---
def test_process_query_happy_path(orchestrator, mock_store, mock_engine):
    """Validates the full RAG cycle: Query -> Embed -> Search -> Generate."""
    
    # Setup Mocks
    mock_engine.get_embedding.return_value = [0.9, 0.8, 0.7]
    mock_store.search.return_value = [{"text": "Q3 Revenue was up 12%."}]
    mock_engine.generate.return_value = "Based on the report, revenue increased by 12%."
    
    # Execute
    response = orchestrator.process_query("How was Q3?")
    
    # Verify the Pipeline Steps
    mock_engine.get_embedding.assert_called_once_with("How was Q3?")
    mock_store.search.assert_called_once_with([0.9, 0.8, 0.7], limit=2)
    
    # Verify context was properly injected into the prompt
    generated_prompt = mock_engine.generate.call_args[0][0]
    assert "Q3 Revenue was up 12%." in generated_prompt
    assert "How was Q3?" in generated_prompt
    
    # Verify final output
    assert response == "Based on the report, revenue increased by 12%."


# --- 2. Edge Cases ---
def test_process_query_no_context_found(orchestrator, mock_store, mock_engine):
    """Validates behavior when the Vector Store has no relevant documents."""
    
    mock_engine.get_embedding.return_value = [0.1]
    mock_store.search.return_value = [] # Empty DB
    mock_engine.generate.return_value = "I don't know."
    
    response = orchestrator.process_query("What is the secret code?")
    
    # The generation should still happen, just with empty context
    mock_engine.generate.assert_called_once()
    generated_prompt = mock_engine.generate.call_args[0][0]
    assert "Context: \n" in generated_prompt
    assert response == "I don't know."

def test_process_query_empty_string(orchestrator, mock_store, mock_engine):
    """Validates the orchestrator immediately rejects empty queries."""
    
    response = orchestrator.process_query("   ")
    
    assert response == "Error: Empty query provided."
    mock_engine.get_embedding.assert_not_called()


# --- 3. Error Handling ---
def test_process_query_llm_down(orchestrator, mock_store, mock_engine):
    """Validates graceful failure if the Ollama engine crashes or is offline."""
    
    mock_engine.get_embedding.side_effect = ConnectionError("Ollama is offline")
    
    response = orchestrator.process_query("Summarize Q3.")
    
    assert "Error processing query" in response
    mock_store.search.assert_not_called()