from typing import List, Dict, Any, Tuple
from rank_bm25 import BM25Okapi
from src.ingestion.pipeline import tokenize

# Common English stop words to filter out for search relevance
STOP_WORDS = {
    "when", "must", "be", "a", "an", "the", "in", "on", "at", "for", "to", "of", 
    "and", "or", "is", "are", "what", "should", "i", "do", "if", "does", "how", 
    "with", "by", "that", "this", "these", "those", "have", "has", "had", "we",
    "you", "he", "she", "it", "they", "them", "my", "your", "his", "her", "their"
}

class BM25Retriever:
    """Lexical keyword retriever using BM25 Okapi algorithm with stop word filtering."""
    
    def __init__(self, chunks: List[Dict[str, Any]]):
        self.chunks = chunks
        self.corpus_tokens = []
        for c in chunks:
            tokens = [t for t in tokenize(c["text"]) if t not in STOP_WORDS]
            self.corpus_tokens.append(tokens)
            
        self.bm25 = BM25Okapi(self.corpus_tokens) if chunks else None

    def search(self, query: str, top_k: int = 10) -> List[Tuple[float, int]]:
        """
        Search the corpus for the query.
        Returns a list of (score, chunk_index) sorted by relevance.
        """
        if not self.bm25 or not query.strip():
            return []
            
        q_tokens = [t for t in tokenize(query) if t not in STOP_WORDS]
        if not q_tokens:
            # If query is only stop words, return empty
            return []
            
        scores = self.bm25.get_scores(q_tokens)
        
        # Zip, sort, and return top_k
        scored_indices = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(float(score), idx) for idx, score in scored_indices[:top_k]]
