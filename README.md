# SecureHybridRAG

A role-aware, hybrid retrieval RAG application built for demonstration. This application secures document contexts *before* retrieval, fuses lexical (BM25) and neural dense embeddings (SentenceTransformers) using Reciprocal Rank Fusion (RRF), and generates grounded policy answers using Google Gemini.

> [!IMPORTANT]
> **Demo Disclaimer**: The role selector dropdown in the UI is a demonstration mechanism for role-based retrieval filtering and is not a production authentication or authorization system.
> The banking policies used in this system are synthetic demonstration data.

---

## 1. Architecture & RAG Pipeline

```mermaid
flowchart TD
    A[User] --> B[Role Dropdown]
    B --> C[Authorized Document Filter]

    C --> D[BM25 Retrieval]
    C --> E[Dense Embedding Retrieval]

    D --> F[RRF Fusion]
    E --> F

    F --> G[Top-K Evidence]
    G --> H[Gemini]

    H --> I[Grounded Answer]
    G --> I

    I --> J[Sources]
    I --> K[Audit Log]
```

### Authorization Filtering Flow
```mermaid
flowchart TD
    A[Question] --> B[Role Filter]
    B --> C{Relevant Authorized Evidence?}
    C -->|Yes| D[Gemini]
    C -->|No| E[Safe Refusal]
```

---

## 2. Key Components

### Document Ingestion & Vector Database
1. **Markdown Parsing**: Policies are read from `data/policies/` and chunked cleanly on paragraph boundaries (`\n\n`), keeping chunk metadata (source file, allowed roles).
2. **Dense Embeddings**: Chunks are embedded using `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional dense vectors).
3. **Local Store**: Embedded vectors are cached locally in `data/vectorstore/embeddings.npy` along with metadata in `metadata.pkl`. This avoids re-indexing on subsequent startups.

### Pre-Retrieval Filtering
Document chunk access controls are validated **before** retrieval. Chunks matching restricted files (`02_aml_red_flags.md` and `07_compliance_incident.md`) are removed from the searchable subset unless the selected role is `Compliance Manager`.

### Hybrid Retrieval & Fusion
- **BM25**: Keyword matched on the filtered subset of chunks using the Okapi BM25 algorithm.
- **Dense Retrieval**: Uses Cosine Similarity of query dense embeddings against the filtered subset's embeddings.
- **RRF (Reciprocal Rank Fusion)**: Ranks from BM25 and Dense channels are fused:
  $$\text{RRF Score} = \sum_{retriever} \frac{1}{k + \text{rank}}$$
  (with $k = 60$). The top $K=3$ highest-scoring chunks are retrieved.
- **Relevance Threshold**: Discards low-relevance matches. If no source meets the threshold, the system skips LLM generation and outputs a Safe Refusal.

### Gemini Grounding & Safety Fallbacks
- **Grounding Prompt**: Instructs Gemini to answer ONLY using the supplied evidence, avoiding external knowledge or hallucinations. Source IDs (e.g. `[01_kyc_onboarding-1]`) are cited.
- **API Failure Fallbacks**: If the `GEMINI_API_KEY` is missing or the request fails (e.g., rate limits, network outage), the system uses a **Local Grounded Fallback** which extracts the most relevant sentences from the authorized evidence using term overlaps.
- **Safe Refusal**: If no authorized evidence matches the query or role permissions, the system returns a safe refusal message and does not send requests to Gemini.

---

## 3. Project Structure

```
SecureHybridRAG/
│
├── app.py                     # Main server entrypoint (FastAPI)
├── requirements.txt           # Python dependencies
├── .env.example               # Template environment variables
├── README.md                  # System Documentation
│
├── data/
│   ├── policies/              # Policy markdown documents
│   ├── vectorstore/           # Cached embeddings/index
│   └── audit_logs/            # Audit logs (queries.jsonl)
│
├── src/
│   ├── config.py              # Configuration & Constants
│   ├── models.py              # Pydantic schema validation models
│   │
│   ├── ingestion/
│   │   └── pipeline.py        # Chunking & Embedding generation
│   │
│   ├── retrieval/
│   │   ├── bm25.py            # BM25 Keyword retrieval
│   │   ├── dense.py           # Dense vector semantic retrieval
│   │   └── hybrid.py          # Pre-retrieval filtering & RRF
│   │
│   ├── security/
│   │   └── roles.py           # Role definition & filtering logic
│   │
│   ├── generation/
│   │   ├── base.py            # Abstract LLM Provider interface
│   │   └── gemini.py          # Gemini API client & local fallback
│   │
│   └── audit/
│       └── logger.py          # Audit log formatting
│
├── templates/
│   └── index.html             # Clean, minimal frontend dashboard
│
└── static/
    ├── style.css              # Custom light theme stylesheet
    └── app.js                 # API handler
```

---

## 4. Setup & Running

### Installation
1. Clone the project.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Gemini Configuration
1. Copy the environment template:
   ```bash
   copy .env.example .env
   ```
2. Open `.env` and configure your API key:
   ```env
   GEMINI_API_KEY=AIzaSyYourKeyHere...
   GEMINI_MODEL=gemini-2.5-flash
   ```

### Running the App
Start the development server:
```bash
python app.py
```
Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your web browser.

---

## 5. Demo Queries to Test

| # | Demo Role | Test Question | Expected Output | Policy Referenced |
|---|---|---|---|---|
| **1** | Customer Support Officer | "What documents are required before a customer account is activated?" | Grounded KYC account activation rules. | KYC Onboarding |
| **2** | Customer Support Officer | "What should I do if a customer reports a suspicious phishing message?" | Phishing alert protocols. | Account Security |
| **3** | Customer Support Officer | "When must high-risk AML alerts be reviewed?" | **Safe Refusal** (AML is compliance-only). | Restricted |
| **4** | Customer Support Officer | "What are common AML transaction-monitoring red flags?" | **Safe Refusal** (AML is compliance-only). | Restricted |
| **5** | Compliance Manager | "When must high-risk AML alerts be reviewed?" | "within one business day" (AML policy). | AML Red Flags |
| **6** | Compliance Manager | "What information should a compliance incident record contain?" | Incident report guidelines. | Compliance Incident |

---

## 6. Audit Logs
Every session log entry is saved under `data/audit_logs/queries.jsonl` with:
- Timestamp
- User Role
- Query string (truncated for length)
- Retrieved source IDs & scores
- Generation mode (`Gemini`, `Local fallback`, `Safe refusal`)
- Success status

---

## 7. Project Status & Refactoring Log

Here is the summary of the work done during refactoring:

### 1. What was Changed & New Project Structure
The code is now modular and adheres to clean programming practices. The restructured layout is:
```
SecureHybridRAG/
├── app.py                     # Main server entrypoint (FastAPI)
├── requirements.txt           # Python dependencies
├── .env.example               # Template environment variables
├── README.md                  # Project overview & Mermaid diagrams
│
├── data/
│   ├── policies/              # Policy markdown files
│   ├── vectorstore/           # Cached embeddings/metadata (NumPy / Pickle)
│   └── audit_logs/            # Audit logs (queries.jsonl)
│
├── src/
│   ├── config.py              # Central config parameters
│   ├── models.py              # Pydantic schemas for API
│   ├── ingestion/
│   │   └── pipeline.py        # Chunking & Embedding generation
│   ├── retrieval/
│   │   ├── bm25.py            # BM25 Keyword retrieval (rank-bm25)
│   │   ├── dense.py           # Dense vector semantic retrieval
│   │   └── hybrid.py          # Pre-retrieval filtering, query guards & RRF
│   ├── security/
│   │   └── roles.py           # Role definition & filtering logic
│   ├── generation/
│   │   ├── base.py            # Base LLM provider
│   │   └── gemini.py          # Gemini Client & Local Extractive Fallback
│   └── audit/
│       └── logger.py          # JSONL audit log
│
├── templates/
│   └── index.html             # Clean HTML template
└── static/
    ├── style.css              # Custom light theme stylesheet
    └── app.js                 # API connection logic
```

### 2. New Architecture
- **Pre-Retrieval Filtering**: Documents are filtered by role before any retrieval algorithm runs.
- **Security Query Guard**: If an unauthorized role submits queries containing sensitive terms (like "AML" or "compliance incident"), they are immediately blocked at the retrieval layer.
- **RRF Hybrid Search**: Lexical BM25 rank and dense Cosine Similarity rank are combined using Reciprocal Rank Fusion ($k = 60$).

### 3. Gemini Integration Details
- Groq has been entirely removed from the codebase.
- The official `google-genai` Python SDK is used.
- Grounding prompt instructions ensure Gemini only answers using the retrieved evidence and cites source IDs like `[01_kyc_onboarding-1]`.
- Implemented a Local Grounded Fallback that parses and ranks the most relevant sentences from the authorized evidence if the Gemini API key is missing or encounters issues (rate-limits, timeout, errors).

### 4. Retrieval & Vector Database Improvements
- Swapped TF-IDF for `sentence-transformers/all-MiniLM-L6-v2`.
- Implemented a lightweight local Vector Store in `data/vectorstore` that serializes embedded arrays (`npy`) and metadata (`pkl`).
- Added adaptive relevance thresholding to trigger safe refusals on unrelated queries.

### 5. UI Changes
- Designed a minimal, clean, light-colored internal enterprise layout:
  - **Background**: `#f7f7f5` | **Primary buttons/text**: `#1d2e44` / `#222222`.
  - Prominently displays the answer first, with the generation mode badge (`Gemini`, `Local fallback`, `Safe refusal`).
  - Technical details and scores are in an expandable/collapsible details section.

### 6. How to Configure `GEMINI_API_KEY`
Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=AIzaSyYourGeminiApiKeyHere...
GEMINI_MODEL=gemini-2.5-flash
RAG_PORT=8000
```

### 7. How to Run the Project
- Install requirements:
  ```bash
  pip install -r requirements.txt
  ```
- Build/initialize the local vector store index:
  ```bash
  python -c "from src.ingestion.pipeline import VectorStoreManager; VectorStoreManager().build_index()"
  ```
- Start the FastAPI application:
  ```bash
  python app.py
  ```
- Access the web dashboard at: [http://127.0.0.1:8000](http://127.0.0.1:8000)

### 8. Exact Demo Questions to Test & Expected Behavior
- **Support Role** — `"What documents are required before a customer account is activated?"`  
  *Expected*: Grounded answer from the KYC Onboarding policy with citations.
- **Support Role** — `"What should I do if a customer reports a suspicious phishing message?"`  
  *Expected*: Grounded answer from Account Security policy with citations.
- **Support Role** — `"When must high-risk AML alerts be reviewed?"`  
  *Expected*: Safe Refusal (no evidence is retrieved, and Gemini is not queried).
- **Support Role** — `"What are common AML transaction-monitoring red flags?"`  
  *Expected*: Safe Refusal.
- **Compliance Role** — `"When must high-risk AML alerts be reviewed?"`  
  *Expected*: Grounded answer using `02_aml_red_flags-1`.
- **Compliance Role** — `"What information should a compliance incident record contain?"`  
  *Expected*: Grounded answer using `07_compliance_incident-1`.

### 9. Tests Performed
We verified the complete flow using `scratch/test_rag.py` with the following outcomes:
- **Test 1**: Retrieved 3 KYC chunks and answered successfully.
- **Test 2**: Triggered immediate role-based filtering security guard (0 evidence chunks retrieved), returning a Safe Refusal message.
- **Test 3**: Retrieved 3 chunks (including AML) and answered successfully using Gemini.
- **Test 4**: Pure semantic search correctly matched "Someone sent a suspicious message" to the phishing guide and answered appropriately.

### 10. Remaining Limitations
- **Scaling**: The NumPy/Pickle vector store is optimized for small-to-medium files (up to a few thousand chunks). If scaling to millions of documents, a vector database like FAISS/ChromaDB running in a Docker container should be configured.
- **Session Auth**: There is no actual session management (it uses a simple HTTP dropdown state for role demo purposes).

