"""RAG pipeline: retrieve relevant chunks from ChromaDB, answer with Mistral."""
import os
from pathlib import Path

from dotenv import load_dotenv
from mistralai import Mistral
from chromadb import PersistentClient

load_dotenv()

DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION = "knowledge_base"
CHAT_MODEL = "mistral-small-latest"
TOP_K = 6

SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the context "
    "below. If the context doesn't contain the answer, say you don't know based on "
    "the provided documents.\n\nContext:\n{context}"
)


class RAGChatbot:
    def __init__(self):
        api_key = os.environ.get("MISTRAL_API_KEY")
        if not api_key:
            raise RuntimeError("MISTRAL_API_KEY is not set in the environment.")
        self.client = Mistral(api_key=api_key)
        self.collection = PersistentClient(path=str(DB_DIR)).get_collection(name=COLLECTION)

    def answer(self, question: str) -> tuple[str, list[str]]:
        # 1. embed the question
        emb = self.client.embeddings.create(model="mistral-embed", inputs=[question])
        query_vec = emb.data[0].embedding

        # 2. retrieve top-k chunks
        results = self.collection.query(query_embeddings=[query_vec], n_results=TOP_K)
        chunks = results["documents"][0]
        sources = [m["source"] for m in results["metadatas"][0]]

        # 3. generate answer grounded in the retrieved context
        context = "\n\n---\n\n".join(chunks)
        response = self.client.chat.complete(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT.format(context=context)},
                {"role": "user", "content": question},
            ],
        )
        return response.choices[0].message.content, sorted(set(sources))


if __name__ == "__main__":
    bot = RAGChatbot()
    while True:
        q = input("You: ").strip()
        if q.lower() in ("exit", "quit"):
            break
        if not q:
            continue
        answer, sources = bot.answer(q)
        print(f"Bot: {answer}\n  (sources: {', '.join(sources)})\n")
