from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from agent.agent import DocumentAgent
from agent.models import EventType
from agent.tools import list_documents

load_dotenv()

app = FastAPI(title="Document Agent", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = Path(__file__).parent.parent / "static"


class HistoryMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[HistoryMessage] = []


@app.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(content=html)


@app.get("/api/documents")
def get_documents() -> dict:
    return list_documents()


@app.post("/api/chat")
def chat(request: ChatRequest) -> StreamingResponse:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY is not configured")

    agent = DocumentAgent(api_key=api_key)
    history = [{"role": m.role, "content": m.content} for m in request.history]

    def event_stream():
        try:
            for event in agent.run(request.message, history):
                payload = json.dumps({"type": event.type, "data": event.data})
                yield f"data: {payload}\n\n"
        except Exception as exc:  # noqa: BLE001
            error_payload = json.dumps(
                {"type": EventType.ERROR, "data": {"message": str(exc)}}
            )
            yield f"data: {error_payload}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
