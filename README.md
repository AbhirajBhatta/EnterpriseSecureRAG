# SecureHybridRAG - Initial Review Version

This initial-review implementation uses hybrid retrieval (BM25 + TF-IDF vector similarity, fused by RRF), role-aware document filtering, evidence citations, audit logs, and optional Groq GPT-OSS answer generation.

## Run

```powershell
& 'C:\Users\abhir\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' app.py
```

Open `http://127.0.0.1:8000` and try:

- What documents are needed before a customer account is activated?
- When must high-risk AML alerts be reviewed?
- What should I do if a customer reports phishing?

Select **Customer Support Officer** or **Compliance Manager** in the UI. The support role cannot retrieve AML or compliance-incident procedures.

## Enable Groq GPT-OSS answers

The app works locally without a key. Create `.env` next to `app.py` (do not edit `.env.example`) containing:

```text
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

Restart the server after saving the file. Never put a key in `app.py`. `.env.example` is a template and `.env` is ignored by Git.

## Included

- A local synthetic banking-policy corpus (`data/policies/`)
- Chunking, TF-IDF vector indexing, and BM25 keyword retrieval
- Reciprocal Rank Fusion (RRF) to combine both retrieval rankings
- Browser chat interface with role selector and JSON endpoint at `/api/ask?q=...&role=support`
- Retrieval-layer role filtering, evidence with RRF contribution, and local query audit logs
- Optional evidence-bound Groq GPT-OSS answers, with a safe local fallback

## Deliberately deferred

- Neural embeddings to replace the TF-IDF vector baseline, and reranking
- Evaluation set, metrics, and slides

No real banking data is used.
