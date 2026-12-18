import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from main import ask, get_history

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="AI Research Assistant",
    description=(
        "LangChain agent (Gemini + Tavily web search + calculator) with "
        "per-thread conversation memory and structured responses."
    ),
    version="1.0.0",
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    thread_id: str | None = Field(
        default=None,
        description=(
            "Reuse the same thread_id to keep conversation context. "
            "Leave empty to start a new conversation."
        ),
    )


class Source(BaseModel):
    title: str
    url: str


class ChatResponse(BaseModel):
    thread_id: str
    route: str  # calculator, web_search or model_knowledge
    tools_used: list[str]
    type: str  # math or general
    result: str
    sources: list[Source]
    date: str


class Message(BaseModel):
    role: str
    content: str


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    thread_id = body.thread_id or str(uuid.uuid4())
    try:
        reply = ask(body.question, thread_id)
    except Exception as exc:  # model or search failure
        raise HTTPException(status_code=502, detail=f"Agent error: {exc}") from exc
    return ChatResponse(thread_id=thread_id, **reply)


@app.get("/threads/{thread_id}/history", response_model=list[Message])
def history(thread_id: str):
    messages = get_history(thread_id)
    if not messages:
        raise HTTPException(status_code=404, detail="Thread not found")
    return messages
