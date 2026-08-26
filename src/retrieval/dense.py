from typing import List, Dict, Any, Tuple
import numpy as np
from src.ingestion.pipeline import VectorStoreManager

class DenseRetriever:
    """Semantic vector retriever using SentenceTransformers and local storage."""
    
    def __init__(self, store_manager: VectorStoreManager):
        self.store_manager = store_manager

    def search(self, query: str, top_k: int = 10) -> List[Tuple[float, int]]:
        """
        Computes query embedding and returns top_k matching (score, chunk_index) pairs.
        """
        if not query.strip() or self.store_manager.embeddings.size == 0:
            return []
            
        # Encode query
        q_embedding = self.store_manager.model.encode(query, show_progress_bar=False)
        return self.store_manager.search(q_embedding, top_k=top_k)
