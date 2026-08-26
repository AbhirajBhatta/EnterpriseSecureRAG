import os
import re
import pickle
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
from src.config import DOCS_DIR, VECTORSTORE_DIR, ROLES, RESTRICTED_DOCUMENTS, EMBEDDING_MODEL_NAME

TOKEN_PATTERN = re.compile(r'[a-zA-Z0-9]+')

def tokenize(text: str) -> List[str]:
    """Helper to tokenize text into lowercase word tokens."""
    return TOKEN_PATTERN.findall(text.lower())

def chunk_document(file_path: Path, max_chunk_words: int = 120) -> List[Dict[str, Any]]:
    """
    Reads a markdown file, extracts the main title, and splits the content
    into semantically coherent chunks based on paragraphs.
    """
    raw_content = file_path.read_text(encoding="utf-8")
    
    # Extract document title
    title = file_path.stem
    for line in raw_content.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            break
            
    # Extract paragraphs (skipping the main title)
    paragraphs = [p.strip() for p in raw_content.split("\n\n") if p.strip() and not p.startswith("# ")]
    
    chunks = []
    current_chunk_paragraphs = []
    current_word_count = 0
    
    for p in paragraphs:
        p_word_count = len(tokenize(p))
        # If adding this paragraph exceeds limit, finalize current chunk
        if current_chunk_paragraphs and (current_word_count + p_word_count > max_chunk_words):
            chunk_text = "\n\n".join(current_chunk_paragraphs)
            chunks.append(chunk_text)
            current_chunk_paragraphs = []
            current_word_count = 0
            
        current_chunk_paragraphs.append(p)
        current_word_count += p_word_count
        
    if current_chunk_paragraphs:
        chunks.append("\n\n".join(current_chunk_paragraphs))
        
    # Build metadata for each chunk
    chunk_objects = []
    for i, text in enumerate(chunks):
        # Determine allowed roles
        filename = file_path.name
        if filename in RESTRICTED_DOCUMENTS:
            allowed_roles = list(RESTRICTED_DOCUMENTS[filename])
        else:
            allowed_roles = list(ROLES.keys())
            
        chunk_objects.append({
            "id": f"{file_path.stem}-{i+1}",
            "title": title,
            "file": filename,
            "text": text,
            "roles": sorted(allowed_roles)
        })
        
    return chunk_objects

class VectorStoreManager:
    """Manages embedding generation, local storage, and vector searches."""
    
    def __init__(self, store_dir: Path = VECTORSTORE_DIR):
        self.store_dir = store_dir
        self.metadata_path = store_dir / "metadata.pkl"
        self.embeddings_path = store_dir / "embeddings.npy"
        self._model = None
        self.chunks: List[Dict[str, Any]] = []
        self.embeddings: np.ndarray = np.array([])

    @property
    def model(self):
        """Lazy load SentenceTransformer to save resources when not encoding."""
        if self._model is None:
            self._model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
        return self._model

    def build_index(self) -> int:
        """Loads all documents, chunks them, computes embeddings, and saves them."""
        all_chunks = []
        md_files = sorted(DOCS_DIR.glob("*.md"))
        
        for filepath in md_files:
            all_chunks.extend(chunk_document(filepath))
            
        if not all_chunks:
            return 0
            
        texts = [c["text"] for c in all_chunks]
        embeddings = self.model.encode(texts, show_progress_bar=False)
        
        # Save to local store
        self.store_dir.mkdir(parents=True, exist_ok=True)
        with open(self.metadata_path, "wb") as f:
            pickle.dump(all_chunks, f)
        np.save(self.embeddings_path, embeddings)
        
        self.chunks = all_chunks
        self.embeddings = np.array(embeddings)
        return len(all_chunks)

    def load_index(self) -> bool:
        """Loads the precomputed vector store. Returns True if successful."""
        if self.metadata_path.exists() and self.embeddings_path.exists():
            try:
                with open(self.metadata_path, "rb") as f:
                    self.chunks = pickle.load(f)
                self.embeddings = np.load(self.embeddings_path)
                return True
            except Exception:
                return False
        return False

    def search(self, query_vector: np.ndarray, top_k: int = 10) -> List[Tuple[float, int]]:
        """Performs cosine similarity search against index, returning (score, index)."""
        if self.embeddings.size == 0:
            return []
            
        # Compute Cosine Similarity
        # Normalize vectors for simple dot-product similarity
        norm_query = query_vector / (np.linalg.norm(query_vector) or 1.0)
        norm_embeddings = self.embeddings / np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        
        scores = np.dot(norm_embeddings, norm_query)
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        return [(float(scores[idx]), idx) for idx in top_indices]
