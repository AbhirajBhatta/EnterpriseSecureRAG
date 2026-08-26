import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.ingestion.pipeline import VectorStoreManager
import numpy as np

vm = VectorStoreManager()
vm.load_index()

def print_scores(q, role):
    print(f"\n================ QUERY: {q} (Role: {role}) ================")
    all_chunks = vm.chunks
    from src.security.roles import filter_chunks_by_role
    from src.retrieval.bm25 import BM25Retriever
    
    authorized_chunks = filter_chunks_by_role(all_chunks, role)
    authorized_ids = {c["id"] for c in authorized_chunks}
    authorized_indices = [i for i, c in enumerate(all_chunks) if c["id"] in authorized_ids]
    
    bm25_retriever = BM25Retriever(authorized_chunks)
    bm25_results = bm25_retriever.search(q, top_k=10)
    
    q_emb = vm.model.encode(q, show_progress_bar=False)
    norm_q = q_emb / np.linalg.norm(q_emb)
    sub_embeddings = vm.embeddings[authorized_indices]
    norm_sub = sub_embeddings / np.linalg.norm(sub_embeddings, axis=1, keepdims=True)
    scores = np.dot(norm_sub, norm_q)
    
    print("--- BM25 Results (score, chunk id, text) ---")
    for score, idx in bm25_results:
        print(f"BM25 Score: {score:.4f} | Chunk: {authorized_chunks[idx]['id']} | Text: {authorized_chunks[idx]['text'][:60]}")
        
    print("\n--- Dense Results (score, chunk id, text) ---")
    sorted_dense = sorted(zip(scores, range(len(scores))), key=lambda x: x[0], reverse=True)
    for score, idx in sorted_dense:
        print(f"Dense Score: {score:.4f} | Chunk: {authorized_chunks[idx]['id']} | Text: {authorized_chunks[idx]['text'][:60]}")

print_scores("When must high-risk AML alerts be reviewed?", "support")
print_scores("Someone sent a suspicious message", "support")
