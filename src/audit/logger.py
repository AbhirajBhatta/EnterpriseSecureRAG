import json
from datetime import datetime, timezone
from typing import List, Dict, Any
from src.config import AUDIT_LOGS_DIR

def log_query(
    query: str,
    role: str,
    retrieved_chunks: List[Dict[str, Any]],
    generation_mode: str,
    is_refusal: bool
):
    """
    Append an audit log entry detailing the request, authorization,
    retrieved source metadata, and model execution mode.
    """
    AUDIT_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "role": role,
        "question": query[:500],  # Truncate very long queries for logging safety
        "source_ids": [chunk["id"] for chunk in retrieved_chunks],
        "retrieval_info": [
            {
                "id": chunk["id"],
                "rrf_score": round(chunk["rrf_score"], 4),
                "retrievers": chunk["retrievers"]
            }
            for chunk in retrieved_chunks
        ],
        "generation_mode": generation_mode,
        "status": "refusal" if is_refusal else "success"
    }
    
    audit_file = AUDIT_LOGS_DIR / "queries.jsonl"
    with open(audit_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")
