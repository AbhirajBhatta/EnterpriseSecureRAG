from pydantic import BaseModel
from typing import List, Dict, Any, Optional

class AskRequest(BaseModel):
    q: str
    role: str

class SourceEvidence(BaseModel):
    id: str
    title: str
    file: str
    text: str
    roles: List[str]
    rrf_score: float
    retrievers: List[str]

class AskResponse(BaseModel):
    question: str
    role: str
    answer: str
    generation_mode: str
    sources: List[SourceEvidence]

class HealthResponse(BaseModel):
    status: str
    gemini_configured: bool
    vector_store: bool
    indexed_chunks: int
