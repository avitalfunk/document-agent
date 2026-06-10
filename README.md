# Document Agent

A conversational AI agent that answers natural-language questions about a collection of documents. The agent uses Claude to reason over the files, chains tool calls across multiple documents, and streams its reasoning to the browser in real time.

---

## Quick Start

### Prerequisites

- Python 3.9 or newer
- An [Anthropic API key](https://console.anthropic.com/)

### Installation

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Configure your API key
cp .env.example .env
# Open .env and set ANTHROPIC_API_KEY=sk-ant-...
```

### Run

```bash
uvicorn api.server:app --reload
```

Open **http://localhost:8000** in your browser.

### Tests

```bash
pytest tests/ -v
```

---

## Example Questions

| Type | Example |
|------|---------|
| Single document | "What was decided in the March 12 meeting?" |
| Cross-document | "Did anyone mention Q1 sales in the emails? How do they compare to the actual CSV?" |
| Analytical | "Are there server errors in the log that relate to the config settings?" |
| Structured | "Show me a revenue breakdown by product for completed sales." |

---

## Architecture

```
starter-repo/
├── agent/
│   ├── models.py      # AgentEvent / EventType pydantic models
│   ├── tools.py       # Tool definitions (JSON schema) + implementations
│   └── agent.py       # DocumentAgent — the agentic loop
├── api/
│   └── server.py      # FastAPI: GET /, GET /api/documents, POST /api/chat
├── static/
│   └── index.html     # Single-file chat UI (HTML + CSS + JS)
├── tests/
│   ├── conftest.py
│   ├── test_tools.py  # Tool unit tests against real documents/
│   ├── test_agent.py  # Agent loop tests with mocked Anthropic client
│   └── test_api.py    # API endpoint tests with TestClient
└── documents/         # The document collection
```

### Agent Loop (`agent/agent.py`)

`DocumentAgent.run()` is a synchronous iterator that implements the loop from scratch:

1. Build `messages` from history + the new user message.
2. Call the Claude API with tool definitions.
3. Emit `TEXT_DELTA` events for any text blocks in the response.
4. For each `tool_use` block: emit `TOOL_CALL`, execute the tool, emit `TOOL_RESULT`.
5. Append the assistant message and tool results to `messages`, then go to step 2.
6. When Claude returns a response with no tool calls, emit `DONE` and return.
7. A `MAX_ITERATIONS` guard prevents infinite loops.

### Tools (`agent/tools.py`)

| Tool | Purpose |
|------|---------|
| `list_documents` | Discover available files (filename, size, extension) |
| `read_document` | Read the full text of any file |
| `search_document` | Case-insensitive keyword search — returns matching lines with line numbers |
| `analyze_csv` | Structured CSV analysis: normalises casing, strips `$` prefixes, flags missing fields, computes revenue/unit totals by status, optional group-by |

All file access is sandboxed — path traversal attempts (`../`) are rejected.

### Streaming (`api/server.py`)

`POST /api/chat` returns a `text/event-stream` response. The frontend reads the stream with the Fetch API and renders events in real time:

- **`tool_call`** → shows an expandable trace item with the tool name and inputs
- **`tool_result`** → updates the trace item with the actual result
- **`text_delta`** → appends text to the assistant message bubble (markdown rendered)
- **`done`** → finalises the turn; reveals the ✏️ correction button
- **`error`** → displays an inline error message

### Correction Mechanism

Each completed agent response shows a **✏️ Correct this answer** button. Clicking it opens an inline form where the user describes what's wrong. The correction is packaged as a structured `[CORRECTION]` message and sent to the agent with the full conversation history, so the agent re-verifies against the source documents and delivers a revised answer.

### Conversation History

Each HTTP request carries the full text history (user/assistant turns). Tool call details are shown in the UI trace but not stored in history — the agent re-calls tools as needed on follow-ups. Correction messages are stored verbatim so the agent retains the correction context across subsequent turns. This keeps the API stateless and the history format simple.

---

## Design Decisions

**No agent framework.** The loop in `agent.py` is ~40 lines. Using LangChain or similar would have hidden the core logic the assignment is testing.

**SSE over WebSockets.** Server-Sent Events are one-directional and fit perfectly for streaming agent output to the browser. They work over plain HTTP with no extra dependencies.

**Stateless server.** History lives on the client and is sent with each request. This makes the server horizontally scalable and trivially testable.

**Separate agent/ from api/.** The agent has zero web dependencies. It can be imported and tested without starting a server, and could be wrapped in a CLI or different framework without changes.

**Real data quality handling.** `analyze_csv` cleans and reports inconsistencies rather than silently dropping bad rows, because production data is always messy and an agent should be transparent about it.

**Correction as a first-class feature.** The UI surfaces a correction button on every agent response. Corrections are sent as structured messages with the full history, so the agent can re-read documents and revise — not just acknowledge the feedback.

---

## LLM Used

**Claude Sonnet 4.6** (`claude-sonnet-4-6`) via the [Anthropic Python SDK](https://github.com/anthropics/anthropic-sdk-python).

## AI Coding Tools Used

**Claude Code** was used as an AI coding assistant during development — for code suggestions, debugging, and implementation guidance.
