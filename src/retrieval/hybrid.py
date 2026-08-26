import numpy as np
from typing import List, Dict, Any, Tuple
from src.config import TOP_K, RRF_K, SIMILARITY_THRESHOLD
from src.security.roles import filter_chunks_by_role
from src.retrieval.bm25 import BM25Retriever
from src.ingestion.pipeline import VectorStoreManager

class HybridRetriever:
    """
    RRF Hybrid retriever that filters chunks by role BEFORE performing search.
    Implements adaptive relevance thresholds and security query guards.
    """
    
    def __init__(self, store_manager: VectorStoreManager):
        self.store_manager = store_manager

    def search(self, query: str, role: str, limit: int = TOP_K) -> List[Dict[str, Any]]:
        """
        Filters chunks, runs BM25 & Dense retrieval on the authorized subset,
        fuses the ranks using Reciprocal Rank Fusion, and returns top chunks.
        """
        # Security query guard: prevent support role from querying compliance-only terms
        query_lower = query.lower()
        if role != "compliance":
            restricted_terms = ["aml", "red flag", "compliance incident", "laundering"]
            if any(term in query_lower for term in restricted_terms):
                return []  # Immediate safe refusal trigger
                
        all_chunks = self.store_manager.chunks
        if not all_chunks:
            return []
            
        # 1. Filter chunks BEFORE retrieval
        authorized_chunks = filter_chunks_by_role(all_chunks, role)
        if not authorized_chunks:
            return []
            
        # Get corresponding embedding indices
        authorized_ids = {c["id"] for c in authorized_chunks}
        authorized_indices = [i for i, c in enumerate(all_chunks) if c["id"] in authorized_ids]
        
        # 2. Run BM25 on the authorized subset
        bm25_retriever = BM25Retriever(authorized_chunks)
        bm25_results = bm25_retriever.search(query, top_k=10)
        
        # 3. Run Dense retrieval on the authorized subset
        if not query.strip() or self.store_manager.embeddings.size == 0:
            dense_results = []
        else:
            q_emb = self.store_manager.model.encode(query, show_progress_bar=False)
            norm_q = q_emb / (np.linalg.norm(q_emb) or 1.0)
            
            # Sub-select embeddings
            sub_embeddings = self.store_manager.embeddings[authorized_indices]
            norm_sub = sub_embeddings / np.linalg.norm(sub_embeddings, axis=1, keepdims=True)
            
            scores = np.dot(norm_sub, norm_q)
            # Find top results in the subset
            top_sub_indices = np.argsort(scores)[::-1][:10]
            dense_results = [(float(scores[idx]), idx) for idx in top_sub_indices]
            
        # 4. Relevance Verification & Thresholding
        max_dense_score = max([score for score, _ in dense_results], default=0.0)
        max_bm25_score = max([score for score, _ in bm25_results], default=0.0)
        
        # Adaptive Thresholds:
        # If there is zero keyword overlap (BM25 score is 0.0), we require a high dense score (e.g. 0.45)
        # to ensure it's a true semantic match and not just matching stop words or generic concepts.
        # If there is keyword overlap (BM25 score > 0), we use a lower threshold (e.g. 0.20).
        if max_bm25_score <= 0.0:
            if max_dense_score < 0.45:
                return []  # Discard as irrelevant
        else:
            if max_dense_score < 0.20:
                return []  # Discard as irrelevant
            
        # 5. Perform Reciprocal Rank Fusion (RRF)
        fused = {}
        
        # Apply BM25 Rankings
        for rank, (score, idx) in enumerate(sorted(bm25_results, key=lambda x: x[0], reverse=True), 1):
            if score <= 0:
                continue
            chunk = authorized_chunks[idx]
            chunk_id = chunk["id"]
            if chunk_id not in fused:
                fused[chunk_id] = {**chunk, "rrf_score": 0.0, "retrievers": []}
            fused[chunk_id]["rrf_score"] += 1.0 / (RRF_K + rank)
            fused[chunk_id]["retrievers"].append(f"BM25 #{rank}")
            
        # Apply Dense Rankings
        for rank, (score, idx) in enumerate(sorted(dense_results, key=lambda x: x[0], reverse=True), 1):
            chunk = authorized_chunks[idx]
            chunk_id = chunk["id"]
            if score < 0.20:
                continue
            if chunk_id not in fused:
                fused[chunk_id] = {**chunk, "rrf_score": 0.0, "retrievers": []}
            fused[chunk_id]["rrf_score"] += 1.0 / (RRF_K + rank)
            fused[chunk_id]["retrievers"].append(f"Dense #{rank} (sim: {score:.3f})")
            
        # Sort and return top results
        sorted_results = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
        return sorted_results[:limit]
