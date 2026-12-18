import base64
import ast
import json
import operator
import math
import os
import re
from datetime import date
from langchain_tavily import TavilySearch
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
# Load environment variables
load_dotenv()
memory=InMemorySaver()
# Initialize Gemini model
model = init_chat_model(
    model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
    model_provider="google_genai", 
)
# Calculator tool with validation
@tool
def calculator(expression: str) -> str:
    """Calculate a mathematical expression using basic arithmetic."""

    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }

    def evaluate(node):

        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value

        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
            value = evaluate(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value

        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            left = evaluate(node.left)
            right = evaluate(node.right)

            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent too large")

            return operators[type(node.op)](left, right)

        raise ValueError("Unsupported expression")

    try:
        if not isinstance(expression, str) or not expression.strip():
            return "Error: Expression cannot be empty."

        if len(expression) > 100:
            return "Error: Expression is too long."

        tree = ast.parse(expression, mode="eval")
        result = evaluate(tree.body)

        if isinstance(result, float) and not math.isfinite(result):
            return "Error: Result is not finite."

        return str(result)

    except ZeroDivisionError:
        return "Error: Division by zero is not allowed."

    except (SyntaxError, ValueError, TypeError, OverflowError):
        return "Error: Invalid or unsupported expression."


# Register tools
tavily_tool=TavilySearch(max_results=5, topic='general')
tools = [calculator,tavily_tool]

# System prompt: same Type / Result / Date format, with routing rules
SYSTEM_PROMPT = """
    You are a helpful assistant.

    Always respond using this exact format:

    Type: <math or general>
    Result: <answer>
    Date: <today's date>

    Rules:
    1. If the question involves mathematical calculations,
       set Type to math and use the calculator tool.
    2. For all other questions, set Type to general.
    3. Put the final answer in Result.
    4. Include today's date in Date.
    5. Do not add any text outside this format.
    6. If the question is related to current real-time data (news, prices,
       scores, weather, recent events, people in their current roles),
       use TavilySearch from Tools.
    7. For stable general knowledge (concepts, definitions, explanations,
       coding or writing help, small talk), answer directly without any tool.
    8. Use the earlier messages in this conversation for follow-up questions.
       Never invent facts or links.
    """


@dynamic_prompt
def prompt_with_today(request: ModelRequest) -> str:
    """Give the model the real date on every call so the Date field is correct."""
    return SYSTEM_PROMPT + f"\nToday's date is {date.today().isoformat()}."


# Initialize agent (checkpointer=memory gives every thread_id its own memory)
agent = create_agent(
    model=model,
    tools=tools,
    middleware=[prompt_with_today],
    checkpointer=memory,
)


# ---------------------------------------------------------------------------
# Helpers used by the web app (app.py)
# ---------------------------------------------------------------------------
def _message_text(content) -> str:
    """Gemini can return a plain string or a list of content blocks."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "".join(parts)


def parse_response(text: str) -> dict:
    """Turn 'Type: ..  Result: ..  Date: ..' into a dict."""
    clean = text.replace("**", "").strip()
    match = re.search(
        r"Type:\s*(?P<type>.*?)\s*\n\s*Result:\s*(?P<result>.*?)\s*\n\s*Date:\s*(?P<date>.*)\s*$",
        clean,
        re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return {"type": "general", "result": clean, "date": date.today().isoformat()}
    return {
        "type": match.group("type").strip().lower(),
        "result": match.group("result").strip(),
        "date": match.group("date").strip(),
    }


def _latest_turn(messages) -> list:
    """Messages created for the newest question (after the last human message)."""
    last_human = max(
        (i for i, m in enumerate(messages) if m.type == "human"), default=-1
    )
    return messages[last_human + 1:]


def tools_used(messages) -> list[str]:
    """Names of the tools the agent called for the newest question."""
    names: list[str] = []
    for message in _latest_turn(messages):
        if message.type == "ai":
            for call in getattr(message, "tool_calls", None) or []:
                if call["name"] not in names:
                    names.append(call["name"])
    return names


def route_for(used: list[str]) -> str:
    """How the question was answered: calculator, web_search or model_knowledge."""
    if "calculator" in used:
        return "calculator"
    if any(name.startswith("tavily") for name in used):
        return "web_search"
    return "model_knowledge"


def collect_sources(messages) -> list[dict]:
    """Links Tavily returned for the newest question (real results, never invented)."""
    sources: list[dict] = []
    seen: set[str] = set()
    for message in _latest_turn(messages):
        if message.type != "tool" or not (message.name or "").startswith("tavily"):
            continue
        data = message.content
        if isinstance(data, list):
            data = _message_text(data)
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except ValueError:
                continue
        if not isinstance(data, dict):
            continue
        for result in data.get("results") or []:
            url = result.get("url")
            if url and url not in seen:
                seen.add(url)
                sources.append({"title": result.get("title") or url, "url": url})
    return sources


def ask(question: str, thread_id: str) -> dict:
    """Ask one question. The same thread_id continues the same conversation."""
    response = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"configurable": {"thread_id": thread_id}},
    )
    messages = response["messages"]
    reply = parse_response(_message_text(messages[-1].content))
    used = tools_used(messages)
    reply["tools_used"] = used
    reply["route"] = route_for(used)
    reply["sources"] = collect_sources(messages)
    return reply


def get_history(thread_id: str) -> list[dict]:
    """Saved conversation for a thread (questions and answers only)."""
    state = agent.get_state({"configurable": {"thread_id": thread_id}})
    history = []
    for message in state.values.get("messages", []):
        if message.type not in ("human", "ai"):
            continue
        text = _message_text(message.content).strip()
        if text:
            role = "user" if message.type == "human" else "assistant"
            history.append({"role": role, "content": text})
    return history


if __name__ == "__main__":
    # Original image demo (run with: python main.py). Needs husky.jpg in this folder.
    with open("husky.jpg", "rb") as image_file:
        image_data = base64.b64encode(image_file.read()).decode("utf-8")
    # Invoke agent

    # First conversation
    message = {
        "role": "user",
        "content": [
            {
                "type": "text",
                "text": "What animal is in this picture?"
            },
            {
                "type": "image",
                "base64": image_data,
                "mime_type": "image/jpeg"
            }
        ]
    }
    response = agent.invoke(
        {"messages": [message]},
        config={"configurable": {"thread_id": "demo"}},
    )

    print(_message_text(response["messages"][-1].content))
