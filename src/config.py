import os
from pathlib import Path
from dotenv import load_dotenv

# Base paths
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
DOCS_DIR = DATA_DIR / "policies"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"
AUDIT_LOGS_DIR = DATA_DIR / "audit_logs"

# Ensure directories exist
DOCS_DIR.mkdir(parents=True, exist_ok=True)
VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)
AUDIT_LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Load environment variables
load_dotenv(ROOT_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
RAG_PORT = int(os.getenv("RAG_PORT", "8000"))

# Role Definitions
ROLES = {
    "support": "Customer Support Officer",
    "compliance": "Compliance Manager"
}

# Restricted documents which require compliance role
RESTRICTED_DOCUMENTS = {
    "02_aml_red_flags.md": {"compliance"},
    "07_compliance_incident.md": {"compliance"}
}

# System settings
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 3
RRF_K = 60
SIMILARITY_THRESHOLD = 0.15 # Minimum score to prevent retrieving random junk
