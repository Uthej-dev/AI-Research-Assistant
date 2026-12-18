import json
import os
import sys
from typing import Any

os.environ.setdefault("GOOGLE_API_KEY", "test-key")
os.environ.setdefault("TAVILY_API_KEY", "test-key")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from fastapi.testclient import TestClient
from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

import app as app_module
import main as agent_module

SEARCH_RESULT = {
    "results": [
        {"title": "Example Source", "url": "https://example.com/a", "content": "x"},
        {"title": "Another Source", "url": "https://example.com/b", "content": "y"},
    ]
}


@tool
def tavily_search(query: str) -> str:
    """Fake web search used in tests."""
    return json.dumps(SEARCH_RESULT)


class FakeModel(BaseChatModel):
    """Picks a tool from the question text, then answers in Type/Result/Date format."""

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any):
        last = messages[-1]
        if last.type == "human" and "calc" in str(last.content):
            msg = AIMessage(
                content="",
                tool_calls=[{"name": "calculator", "args": {"expression": "2+3*4"}, "id": "1"}],
            )
        elif last.type == "human" and "search" in str(last.content):
            msg = AIMessage(
                content="",
                tool_calls=[{"name": "tavily_search", "args": {"query": "q"}, "id": "1"}],
            )
        else:
            asked = len([m for m in messages if m.type == "human"])
            has_date = "Today's date is" in str(messages[0].content)
            tool_output = last.content if last.type == "tool" else "none"
            kind = "math" if tool_output == "14" else "general"
            msg = AIMessage(
                content=(
                    f"Type: {kind}\n"
                    f"Result: questions={asked} date_in_prompt={has_date} tool_output={tool_output[:20]}\n"
                    "Date: 2026-12-18"
                )
            )
        return ChatResult(generations=[ChatGeneration(message=msg)])


@pytest.fixture()
def client(monkeypatch):
    test_agent = create_agent(
        model=FakeModel(),
        tools=[agent_module.calculator, tavily_search],
        middleware=[agent_module.prompt_with_today],
        checkpointer=InMemorySaver(),
    )
    monkeypatch.setattr(agent_module, "agent", test_agent)
    return TestClient(app_module.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_index_page(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "AI Research Assistant" in page.text


def test_web_search_route_with_sources(client):
    data = client.post("/chat", json={"question": "please search", "thread_id": "t1"}).json()
    assert data["route"] == "web_search"
    assert data["tools_used"] == ["tavily_search"]
    assert data["date"] == "2026-12-18"
    assert [s["url"] for s in data["sources"]] == [
        "https://example.com/a",
        "https://example.com/b",
    ]
    assert "date_in_prompt=True" in data["result"]


def test_calculator_route(client):
    data = client.post("/chat", json={"question": "calc this"}).json()
    assert data["route"] == "calculator"
    assert data["type"] == "math"
    assert data["sources"] == []
    assert "tool_output=14" in data["result"]


def test_model_knowledge_route(client):
    data = client.post("/chat", json={"question": "what is an API"}).json()
    assert data["route"] == "model_knowledge"
    assert data["tools_used"] == []
    assert data["sources"] == []


def test_route_resets_each_question(client):
    client.post("/chat", json={"question": "please search", "thread_id": "R"})
    data = client.post("/chat", json={"question": "now plain", "thread_id": "R"}).json()
    assert data["route"] == "model_knowledge"
    assert data["sources"] == []


def test_memory_is_per_thread(client):
    first = client.post("/chat", json={"question": "one", "thread_id": "A"}).json()
    second = client.post("/chat", json={"question": "two", "thread_id": "A"}).json()
    other = client.post("/chat", json={"question": "three", "thread_id": "B"}).json()
    assert "questions=1" in first["result"]
    assert "questions=2" in second["result"]
    assert "questions=1" in other["result"]


def test_new_thread_id_is_generated(client):
    assert client.post("/chat", json={"question": "hi"}).json()["thread_id"]


def test_history(client):
    client.post("/chat", json={"question": "hello", "thread_id": "H"})
    history = client.get("/threads/H/history").json()
    assert history[0] == {"role": "user", "content": "hello"}
    assert history[-1]["role"] == "assistant"
    assert client.get("/threads/missing/history").status_code == 404


def test_empty_question_rejected(client):
    assert client.post("/chat", json={"question": ""}).status_code == 422


def test_parse_response_fallback():
    parsed = agent_module.parse_response("just some text")
    assert parsed["result"] == "just some text"


def test_parse_response_handles_bold_labels():
    parsed = agent_module.parse_response("**Type:** math\n**Result:** 84\n**Date:** today")
    assert parsed == {"type": "math", "result": "84", "date": "today"}


@pytest.mark.parametrize(
    "expression, expected",
    [("2+3*4", "14"), ("(3+4)**2", "49"), ("15/100*2480", "372.0"), ("-5 + 2", "-3")],
)
def test_calculator_valid(expression, expected):
    assert agent_module.calculator.invoke({"expression": expression}) == expected


@pytest.mark.parametrize(
    "expression",
    ["", "1/0", "2**1000", "__import__('os').system('ls')", "abc", "1+" * 60],
)
def test_calculator_rejects_bad_input(expression):
    assert agent_module.calculator.invoke({"expression": expression}).startswith("Error")
