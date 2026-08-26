import logging
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from src.config import RAG_PORT, VECTORSTORE_DIR
from src.models import AskRequest, AskResponse, HealthResponse
from src.ingestion.pipeline import VectorStoreManager
from src.retrieval.hybrid import HybridRetriever
from src.generation.gemini import GeminiProvider
from src.audit.logger import log_query

# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="SecureHybridRAG API", version="1.0.0")

# Setup folder structure references
ROOT_DIR = Path(__file__).parent
STATIC_DIR = ROOT_DIR / "static"
TEMPLATES_DIR = ROOT_DIR / "templates"

# Ensure folders exist
STATIC_DIR.mkdir(parents=True, exist_ok=True)
TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Core RAG components
vector_manager = VectorStoreManager()
hybrid_retriever = None
gemini_provider = None

@app.on_event("startup")
async def startup_event():
    global hybrid_retriever, gemini_provider
    logger.info("Initializing SecureHybridRAG Services...")
    
    # 1. Load or Build Vector Index
    if not vector_manager.load_index():
        logger.info("Local index not found or invalid. Building index from policies...")
        indexed_count = vector_manager.build_index()
        logger.info(f"Ingestion complete. Chunks indexed: {indexed_count}")
    else:
        logger.info(f"Loaded existing index with {len(vector_manager.chunks)} chunks.")
        
    # 2. Initialize Retriever and Generation Provider
    hybrid_retriever = HybridRetriever(vector_manager)
    gemini_provider = GeminiProvider()
    logger.info("Services initialized successfully.")

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serves the main search dashboard interface."""
    index_html = TEMPLATES_DIR / "index.html"
    if not index_html.exists():
        raise HTTPException(status_code=500, detail="Main HTML template file not found.")
    return HTMLResponse(content=index_html.read_text(encoding="utf-8"), status_code=200)

@app.post("/api/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """
    Main RAG pipeline:
    1. Filter & retrieve authorized chunks (BM25 + Dense)
    2. Fuse ranks with RRF
    3. Generate grounded answer (Gemini / Fallback)
    4. Log audit event
    """
    if not hybrid_retriever or not gemini_provider:
        raise HTTPException(status_code=503, detail="RAG Services are not fully loaded.")
        
    query = request.q.strip()
    role = request.role.strip().lower()
    
    if not query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
        
    try:
        # Retrieve relevant authorized evidence
        retrieved_evidence = hybrid_retriever.search(query, role=role)
        
        # Generate answer
        answer_text, mode = gemini_provider.generate(query, retrieved_evidence)
        
        # Determine if answer was a safe refusal
        is_refusal = (len(retrieved_evidence) == 0) or (mode == "Safe refusal")
        
        # Log to audit log
        log_query(query, role, retrieved_evidence, mode, is_refusal)
        
        return AskResponse(
            question=query,
            role=role,
            answer=answer_text,
            generation_mode=mode,
            sources=retrieved_evidence
        )
        
    except Exception as e:
        logger.error(f"Error processing RAG pipeline: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.get("/api/health", response_model=HealthResponse)
async def health_check():
    """Returns application status and diagnostic information."""
    has_index = len(vector_manager.chunks) > 0
    return HealthResponse(
        status="ok",
        gemini_configured=gemini_provider.configured if gemini_provider else False,
        vector_store=has_index,
        indexed_chunks=len(vector_manager.chunks)
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=RAG_PORT, reload=True)
