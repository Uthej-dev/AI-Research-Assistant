# AI Research Assistant

An AI agent built with LangChain that answers questions with real-time information. It uses Gemini as the model and Tavily web search, keeps conversation context across messages with thread IDs, and returns structured responses. It is served through a FastAPI REST API with an interactive chat UI.

## Features
- **Automatic routing:** the agent decides how to answer each question
  - Calculator tool for maths
  - Tavily web search for current or changing information
  - The model's own knowledge for general questions
- **Chat UI:** a badge on every answer shows which route was used (Calculator, Web search or Model knowledge)
- **Conversation memory:** the same `thread_id` keeps context across messages (LangGraph `InMemorySaver`)
- **Structured responses:** prompt engineering returns `Type`, `Result` and `Date`
- **Real sources:** source links come from the actual Tavily results, not from the model's text
- **Tests:** pytest suite that runs without API keys, using a fake model

## Tech stack
Python, LangChain, LangGraph, Gemini, Tavily, FastAPI

## Project structure
- `main.py`: the agent (model, tools, prompt, memory) and helper functions
- `app.py`: FastAPI app and API endpoints
- `static/index.html`: chat interface
- `tests/test_app.py`: tests

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```
Create a `.env` file:
```
GOOGLE_API_KEY=your-gemini-api-key
TAVILY_API_KEY=your-tavily-api-key
```
Run the server:
```bash
uvicorn app:app --reload
```
- Chat UI: http://127.0.0.1:8000/
- API docs: http://127.0.0.1:8000/docs

## API

`POST /chat`
```json
{ "question": "What is 15% of 2480?", "thread_id": "optional-id" }
```
Response:
```json
{
  "thread_id": "abc-123",
  "route": "calculator",
  "tools_used": ["calculator"],
  "type": "math",
  "result": "372",
  "sources": [],
  "date": "2026-12-18"
}
```
`route` is one of `calculator`, `web_search` or `model_knowledge`. Send the returned `thread_id` with your next request to continue the same conversation.

Other endpoints: `GET /threads/{thread_id}/history` and `GET /health`.

## Tests
```bash
pip install -r requirements-dev.txt
pytest tests
```

## Notes
- Memory is kept in the server process, so it resets when the server restarts.
- `python main.py` runs the original image demo (needs `husky.jpg` in the folder).
