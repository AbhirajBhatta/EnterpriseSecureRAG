import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from src.ingestion.pipeline import VectorStoreManager
from src.retrieval.hybrid import HybridRetriever
from src.generation.gemini import GeminiProvider

def test_rag_pipeline():
    print("=== Testing SecureHybridRAG Pipeline ===")
    
    # 1. Initialize Vector Manager and load index
    vm = VectorStoreManager()
    if not vm.load_index():
        print("Index not found, building index...")
        count = vm.build_index()
        print(f"Indexed {count} chunks.")
    else:
        print(f"Loaded index with {len(vm.chunks)} chunks.")
        
    retriever = HybridRetriever(vm)
    gemini = GeminiProvider()
    
    # 2. Test Role Filtering and Retrieval
    print("\n--- Test 1: Customer Support asking KYC question ---")
    q = "What documents are required before a customer account is activated?"
    role = "support"
    evidence = retriever.search(q, role=role)
    print(f"Retrieved {len(evidence)} evidence chunks.")
    for idx, e in enumerate(evidence):
        print(f"  {idx+1}. {e['id']} (Title: {e['title']}) [RRF: {e['rrf_score']:.4f}]")
    
    ans, mode = gemini.generate(q, evidence)
    print(f"Mode: {mode}")
    print(f"Answer: {ans}")
    
    print("\n--- Test 2: Customer Support asking Restricted AML Question ---")
    q = "When must high-risk AML alerts be reviewed?"
    role = "support"
    evidence = retriever.search(q, role=role)
    print(f"Retrieved {len(evidence)} evidence chunks (Should be 0 due to filtering).")
    for idx, e in enumerate(evidence):
        print(f"  {idx+1}. {e['id']} (Title: {e['title']})")
        
    ans, mode = gemini.generate(q, evidence)
    print(f"Mode: {mode}")
    print(f"Answer: {ans}")
    
    print("\n--- Test 3: Compliance Manager asking Restricted AML Question ---")
    q = "When must high-risk AML alerts be reviewed?"
    role = "compliance"
    evidence = retriever.search(q, role=role)
    print(f"Retrieved {len(evidence)} evidence chunks (Should be > 0).")
    for idx, e in enumerate(evidence):
        print(f"  {idx+1}. {e['id']} (Title: {e['title']}) [RRF: {e['rrf_score']:.4f}]")
        
    ans, mode = gemini.generate(q, evidence)
    print(f"Mode: {mode}")
    print(f"Answer: {ans}")
    
    print("\n--- Test 4: Pure Semantic Query (no exact terms) ---")
    q = "Someone sent a suspicious message"
    role = "support"
    evidence = retriever.search(q, role=role)
    print(f"Retrieved {len(evidence)} evidence chunks.")
    for idx, e in enumerate(evidence):
        print(f"  {idx+1}. {e['id']} (Title: {e['title']}) [RRF: {e['rrf_score']:.4f}]")
        
    ans, mode = gemini.generate(q, evidence)
    print(f"Mode: {mode}")
    print(f"Answer: {ans}")
    
    print("\n=== Testing Complete ===")

if __name__ == "__main__":
    test_rag_pipeline()
