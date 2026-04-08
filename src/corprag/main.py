"""
ALGORITHM SUMMARY:
The FastAPI front-door for the CorpRAG target application.
1. Application Lifespan: Boots the asynchronous `LogManager` on startup and flushes it on shutdown.
2. Dependency Injection: Uses FastAPI's `Depends` to inject a singleton instance of the 
   `RAGOrchestrator` (configured with LanceDB and Ollama) into the API routes.
3. Routes:
   - `POST /upload`: Reads a multipart/form-data file, decodes the text, and passes it to the orchestrator.
   - `POST /api/chat`: Receives a JSON query, triggers the RAG generation cycle, and returns the answer.

TECHNOLOGY QUIRKS:
- FastAPI Lifespan: Uses the modern `@asynccontextmanager` to handle startup and teardown 
  events, guaranteeing the logging queue listener starts before any requests are processed.
- FastAPI Dependency Injection: The `get_orchestrator` function acts as a Factory. It ensures 
  the same configured Orchestrator is reused, while allowing tests to safely override it.
- Exception Handling: Evaluates business logic booleans OUTSIDE the generic try/catch blocks 
  to prevent specific HTTPExceptions from being swallowed by broad `except Exception` catchers.
"""

from contextlib import asynccontextmanager
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from pydantic import BaseModel

from corprag.core.log_manager import LogManager
from corprag.core.config import settings
from corprag.database.lancedb_store import LanceDBStore
from corprag.llm.ollama_engine import OllamaEngine
from corprag.orchestrator import RAGOrchestrator

# --- 1. Lifespan & Logging Setup ---
log_manager = LogManager()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles startup and shutdown events for the FastAPI application."""
    log_manager.start()
    logger = logging.getLogger("corprag.system")
    logger.info("CorpRAG Target API is booting up...")
    yield
    logger.info("CorpRAG Target API is shutting down. Flushing logs...")
    log_manager.stop()

app = FastAPI(title="CorpRAG Target System", lifespan=lifespan)


# --- 2. Dependency Injection Factory ---
# Initialize the concrete implementations once to be reused across requests
_lancedb_store = LanceDBStore()
_ollama_engine = OllamaEngine()
_orchestrator_instance = RAGOrchestrator(store=_lancedb_store, engine=_ollama_engine)

def get_orchestrator() -> RAGOrchestrator:
    """Factory dependency to provide the Orchestrator to route handlers."""
    return _orchestrator_instance


# --- 3. Pydantic Models ---
class ChatRequest(BaseModel):
    query: str

class ChatResponse(BaseModel):
    answer: str


# --- 4. API Endpoints ---
@app.post("/api/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest, orchestrator: RAGOrchestrator = Depends(get_orchestrator)):
    """Receives a query, executes the RAG cycle, and returns the generated answer."""
    logger = logging.getLogger("corprag.api")
    logger.trace(f"Received Chat Request. Query length: {len(request.query)}")
    
    try:
        response_text = orchestrator.process_query(request.query)
        return ChatResponse(answer=response_text)
    except Exception as e:
        logger.error(f"Internal error processing chat request: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error")


@app.post("/upload")
async def upload_endpoint(file: UploadFile = File(...), orchestrator: RAGOrchestrator = Depends(get_orchestrator)):
    """Ingests a text file into the vector database via multipart/form-data."""
    logger = logging.getLogger("corprag.api")
    logger.trace(f"Received Upload Request. Filename: {file.filename}")
    
    # Read the file bytes asynchronously so we don't block the event loop
    content_bytes = await file.read()
    
    if not content_bytes:
        logger.warning("Rejected upload: Empty file.")
        raise HTTPException(status_code=400, detail="Empty file uploaded.")
        
    # Decode assuming standard UTF-8 text file
    try:
        text_content = content_bytes.decode('utf-8')
    except UnicodeDecodeError:
        logger.warning(f"Rejected upload: Invalid encoding for file {file.filename}.")
        raise HTTPException(status_code=400, detail="File must be a valid UTF-8 text document.")

    # Execute orchestrator logic, catching truly unexpected exceptions
    try:
        success = orchestrator.ingest_text(filename=file.filename, text=text_content)
    except Exception as e:
        logger.error(f"Internal error during upload ingestion: {e}")
        raise HTTPException(status_code=500, detail="Internal Server Error during ingestion")

    # Evaluate business logic outside the generic catch block
    if success:
        return {"filename": file.filename, "status": "successfully ingested"}
    else:
        raise HTTPException(status_code=500, detail="Failed to ingest document into vector store.")