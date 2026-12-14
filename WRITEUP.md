# Building a Document-Grounded RAG Chatbot

*A short project write-up — problem, approach, results, and lessons.*

## The problem

LLMs are great at chatting but bad at knowing *your* specifics — they hallucinate when asked about internal docs, product details, or personal notes. I wanted a chatbot that answers questions **only from a given set of documents**, and can prove it.

## The approach

I built a classic RAG pipeline:

1. **Ingest** — documents in `docs/` are split into overlapping chunks, embedded with Mistral's `mistral-embed` model, and stored in a local ChromaDB vector database.
2. **Retrieve** — each user question is embedded and the top-6 most similar chunks are pulled from the vector store.
3. **Generate** — those chunks are injected into the system prompt, and `mistral-small-latest` answers using only that context, citing sources.

The whole thing is served by a FastAPI backend with a minimal HTML/JS chat UI, so it runs as a real web app at `http://localhost:8000`.

## How I verified it works

Rather than eyeballing a few answers, I wrote a test document (`docs/classification_methods_rag_test.txt`) that embeds its own **25-question evaluation suite** (15 single-hop + 10 multi-hop questions with expected answers). `eval.py` runs all of them and checks the answers for the key facts:

```
25/25 passed
```

This covers the failure modes that matter for RAG: paraphrased questions, multi-hop reasoning across sections, and out-of-scope questions (the bot is instructed to say it doesn't know rather than hallucinate).

## Results & demo

The web UI answers questions about the ingested document with source attribution. A screen recording of the demo is in [`assets/demo.mp4`](assets/demo.mp4).

## Lessons and next steps

- **Retrieval quality matters more than model size** — the eval suite caught keyword-level misses that were really retrieval/phrasing issues, fixed by tuning `TOP_K` and chunk size.
- **Always test the "don't know" case** — a RAG system that confidently hallucinates is worse than one that abstains.
- Next steps: PDF ingestion, streaming responses, and a reranker to improve top-k precision.

## Stack

Python · FastAPI · Uvicorn · Mistral API (chat + embeddings) · ChromaDB · HTML/JS
