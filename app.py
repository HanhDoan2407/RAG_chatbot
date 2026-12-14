"""FastAPI server: serves the chat UI and the /api/chat endpoint.

Run:
    .venv/bin/python -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from rag import RAGChatbot

app = FastAPI(title="RAG Chatbot")
bot = RAGChatbot()

BASE_DIR = Path(__file__).parent


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    answer, sources = bot.answer(req.message)
    return ChatResponse(answer=answer, sources=sources)


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
