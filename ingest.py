"""Ingest documents from ./docs into a local ChromaDB vector store.

Usage:
    .venv/bin/python ingest.py
"""
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from mistralai import Mistral
from chromadb import PersistentClient

load_dotenv()

DOCS_DIR = Path(__file__).parent / "docs"
DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION = "knowledge_base"
CHUNK_SIZE = 800   # characters
CHUNK_OVERLAP = 150

SUPPORTED = {".txt", ".md", ".markdown"}


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= size:
        return [text] if text else []

    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            # try to break at the last sentence/space within the window
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("\n"), window.rfind(" "))
            if cut > size // 2:
                end = start + cut + 1
        chunks.append(text[start:end].strip())
        start = end - overlap
    return [c for c in chunks if c]


def load_documents() -> list[tuple[str, str]]:
    """Return list of (source_name, content) for supported files in docs/."""
    docs = []
    for path in sorted(DOCS_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED:
            docs.append((str(path.relative_to(DOCS_DIR)), path.read_text(encoding="utf-8")))
    return docs


def main():
    if not os.environ.get("MISTRAL_API_KEY"):
        raise SystemExit("MISTRAL_API_KEY is not set in the environment.")

    client = Mistral(api_key=os.environ["MISTRAL_API_KEY"])
    db = PersistentClient(path=str(DB_DIR))
    collection = db.get_or_create_collection(name=COLLECTION)

    docs = load_documents()
    if not docs:
        raise SystemExit(f"No .txt/.md files found in {DOCS_DIR}")

    all_chunks, all_metas, all_ids = [], [], []
    for source, content in docs:
        for i, chunk in enumerate(chunk_text(content)):
            all_chunks.append(chunk)
            all_metas.append({"source": source})
            all_ids.append(f"{source}#chunk{i}")

    print(f"Embedding {len(all_chunks)} chunks from {len(docs)} document(s)...")
    # embed in batches of 50
    embeddings = []
    for i in range(0, len(all_chunks), 50):
        batch = all_chunks[i : i + 50]
        resp = client.embeddings.create(model="mistral-embed", inputs=batch)
        embeddings.extend([d.embedding for d in resp.data])

    # fresh collection each ingest
    db.delete_collection(name=COLLECTION)
    collection = db.get_or_create_collection(name=COLLECTION)
    collection.add(ids=all_ids, embeddings=embeddings, documents=all_chunks, metadatas=all_metas)
    print(f"Stored {len(all_ids)} chunks in {DB_DIR} (collection '{COLLECTION}')")


if __name__ == "__main__":
    main()
