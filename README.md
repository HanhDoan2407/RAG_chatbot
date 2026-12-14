# RAG Chatbot — Document-Grounded Q&A Web App

A retrieval-augmented generation (RAG) chatbot that answers questions **strictly from your own documents**, built with Python, FastAPI, Mistral API, and ChromaDB.

![Demo](assets/demo.mp4)

> 📹 Demo video: [`assets/demo.mp4`](assets/demo.mp4) — ask the bot questions about an ingested ML classification guide and watch it answer with source citations.

---

## What it does

- You drop `.txt` / `.md` documents into `docs/` and run one command to index them.
- A web chat UI lets anyone ask questions; answers are grounded in the retrieved document chunks (with source attribution) instead of hallucinating.
- Includes an automated evaluation suite (`eval.py`) that runs 25 question–answer checks against a test document — **currently 25/25 passing**.

## Architecture

```
docs/*.txt,*.md ──► ingest.py ──► chunk ──► mistral-embed ──► ChromaDB (vector store)
                                                                      │
Browser chat UI ◄── FastAPI /api/chat ◄── rag.py ◄── retrieve top-k chunks ──┘
                                        └─► mistral-small-latest answers using only retrieved context
```

| Component | Choice | Why |
|---|---|---|
| LLM | Mistral API (`mistral-small-latest`) | Cheap, fast, high-quality answers |
| Embeddings | Mistral `mistral-embed` | One API key, consistent with the LLM |
| Vector DB | ChromaDB (local, persistent) | Simple, free, no server needed |
| Backend | FastAPI + Uvicorn | Serves API and the chat UI |
| Frontend | Plain HTML/JS chat widget | Zero build step |
| Eval | `eval.py` (25-case suite) | Verifies retrieval + grounded answers |

## Setup

```bash
# 1. Python environment
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Set your Mistral API key (get one at https://console.mistral.ai)
export MISTRAL_API_KEY="your-key-here"

# 3. Index your documents
.venv/bin/python ingest.py        # reads docs/, rebuilds chroma_db/

# 4a. Run the web app
.venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8000
#   open http://localhost:8000

# 4b. ...or chat in the terminal
.venv/bin/python rag.py

# 5. Run the evaluation suite
.venv/bin/python eval.py          # expect: 25/25 passed
```

## Project structure

```
├── ingest.py      # docs/ → chunks → embeddings → ChromaDB
├── rag.py         # retrieve top-k → answer with mistral-small-latest (+ terminal chat)
├── eval.py        # 25-question automated RAG evaluation
├── app.py         # FastAPI server: /api/chat + serves the UI
├── static/index.html
├── docs/          # your knowledge base (sample.md + classification_methods_rag_test.txt)
├── assets/        # demo.mp4 (screen recording)
└── chroma_db/     # generated vector store (gitignored)
```

## Evaluation

`eval.py` runs the 25 test questions embedded in `docs/classification_methods_rag_test.txt` (single-hop Q1–Q15 and multi-hop Q16–Q25) and checks each answer for the key facts of the expected answer:

```
$ .venv/bin/python eval.py
...
25/25 passed
```

## Tuning knobs

- `TOP_K` in `rag.py` — number of retrieved chunks (default 6)
- `CHUNK_SIZE` / `CHUNK_OVERLAP` in `ingest.py` — chunking granularity
- `CHAT_MODEL` in `rag.py` — e.g. swap to `mistral-medium-latest`

## Notes

- Ingestion rebuilds the whole vector store, so re-run it after changing `docs/`.
- Never commit your API key — it is read from the `MISTRAL_API_KEY` env var only.
