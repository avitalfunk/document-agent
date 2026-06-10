"""
Integration tests for the FastAPI server.
The Anthropic client is always mocked — no real API calls.
"""
import json
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from agent.models import AgentEvent, EventType


def _make_events(*events: AgentEvent):
    """Return a callable that acts as DocumentAgent.run(), yielding given events."""
    def run(self, message: str, history: list):  # noqa: ARG001
        yield from events
    return run


def _parse_sse(raw: bytes) -> list[dict]:
    """Parse SSE bytes into a list of event dicts."""
    events = []
    for line in raw.decode().split("\n"):
        if line.startswith("data: "):
            try:
                events.append(json.loads(line[6:]))
            except json.JSONDecodeError:
                pass
    return events


@pytest.fixture()
def client():
    with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}):
        from api.server import app
        yield TestClient(app)


# ── GET / ─────────────────────────────────────────────────────────────────────

class TestRootEndpoint:
    def test_serves_html(self, client):
        res = client.get("/")
        assert res.status_code == 200
        assert "text/html" in res.headers["content-type"]
        assert "<title>Document Agent</title>" in res.text

    def test_html_contains_chat_elements(self, client):
        res = client.get("/")
        assert "messages" in res.text
        assert "sendMessage" in res.text


# ── GET /api/documents ────────────────────────────────────────────────────────

class TestDocumentsEndpoint:
    def test_returns_document_list(self, client):
        res = client.get("/api/documents")
        assert res.status_code == 200
        data = res.json()
        assert "documents" in data
        assert data["count"] == 5

    def test_includes_expected_files(self, client):
        res = client.get("/api/documents")
        names = {d["filename"] for d in res.json()["documents"]}
        assert "meetings.md" in names
        assert "sales-q1.csv" in names


# ── POST /api/chat ────────────────────────────────────────────────────────────

class TestChatEndpoint:
    def test_streams_text_delta_and_done(self, client):
        events_to_emit = [
            AgentEvent(type=EventType.TEXT_DELTA, data={"text": "Hello!"}),
            AgentEvent(type=EventType.DONE, data={}),
        ]

        with patch("api.server.DocumentAgent") as MockAgent:
            MockAgent.return_value.run = _make_events(*events_to_emit).__get__(
                MockAgent.return_value
            )
            res = client.post("/api/chat", json={"message": "Hi", "history": []})

        assert res.status_code == 200
        assert "text/event-stream" in res.headers["content-type"]

        parsed = _parse_sse(res.content)
        types = [e["type"] for e in parsed]
        assert "text_delta" in types
        assert "done" in types

    def test_streams_tool_call_and_result(self, client):
        events_to_emit = [
            AgentEvent(type=EventType.TOOL_CALL, data={"tool": "list_documents", "inputs": {}}),
            AgentEvent(type=EventType.TOOL_RESULT, data={"tool": "list_documents", "result": {"count": 5}}),
            AgentEvent(type=EventType.TEXT_DELTA, data={"text": "There are 5 docs."}),
            AgentEvent(type=EventType.DONE, data={}),
        ]

        with patch("api.server.DocumentAgent") as MockAgent:
            MockAgent.return_value.run = _make_events(*events_to_emit).__get__(
                MockAgent.return_value
            )
            res = client.post("/api/chat", json={"message": "List docs", "history": []})

        parsed = _parse_sse(res.content)
        types = [e["type"] for e in parsed]
        assert "tool_call" in types
        assert "tool_result" in types

    def test_passes_history_to_agent(self, client):
        history = [
            {"role": "user", "content": "Previous question"},
            {"role": "assistant", "content": "Previous answer"},
        ]

        captured = {}

        def run_and_capture(self, message, hist):
            captured["message"] = message
            captured["history"] = hist
            yield AgentEvent(type=EventType.TEXT_DELTA, data={"text": "ok"})
            yield AgentEvent(type=EventType.DONE, data={})

        with patch("api.server.DocumentAgent") as MockAgent:
            MockAgent.return_value.run = run_and_capture.__get__(MockAgent.return_value)
            client.post(
                "/api/chat",
                json={"message": "New question", "history": history},
            )

        assert captured["message"] == "New question"
        assert len(captured["history"]) == 2
        assert captured["history"][0]["role"] == "user"

    def test_missing_api_key_returns_500(self):
        import os
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
        with patch.dict("os.environ", env, clear=True):
            from api.server import app
            c = TestClient(app)
            res = c.post("/api/chat", json={"message": "Hi", "history": []})
        assert res.status_code == 500
        assert "ANTHROPIC_API_KEY" in res.json()["detail"]

    def test_empty_message_is_accepted(self, client):
        """Server should not crash on empty messages — the agent handles it."""
        events_to_emit = [
            AgentEvent(type=EventType.TEXT_DELTA, data={"text": "Ok"}),
            AgentEvent(type=EventType.DONE, data={}),
        ]

        with patch("api.server.DocumentAgent") as MockAgent:
            MockAgent.return_value.run = _make_events(*events_to_emit).__get__(
                MockAgent.return_value
            )
            res = client.post("/api/chat", json={"message": "", "history": []})

        assert res.status_code == 200

    def test_error_event_is_streamed(self, client):
        events_to_emit = [
            AgentEvent(type=EventType.ERROR, data={"message": "Something went wrong"}),
        ]

        with patch("api.server.DocumentAgent") as MockAgent:
            MockAgent.return_value.run = _make_events(*events_to_emit).__get__(
                MockAgent.return_value
            )
            res = client.post("/api/chat", json={"message": "Trigger error", "history": []})

        parsed = _parse_sse(res.content)
        error_events = [e for e in parsed if e["type"] == "error"]
        assert len(error_events) == 1
        assert "Something went wrong" in error_events[0]["data"]["message"]

    def test_invalid_json_body_returns_422(self, client):
        res = client.post(
            "/api/chat",
            content=b"not valid json",
            headers={"Content-Type": "application/json"},
        )
        assert res.status_code == 422

    def test_sse_response_has_correct_content_type(self, client):
        events_to_emit = [
            AgentEvent(type=EventType.DONE, data={}),
        ]
        with patch("api.server.DocumentAgent") as MockAgent:
            MockAgent.return_value.run = _make_events(*events_to_emit).__get__(
                MockAgent.return_value
            )
            res = client.post("/api/chat", json={"message": "Hi", "history": []})
        assert "text/event-stream" in res.headers["content-type"]

    def test_correction_message_forwarded_intact(self, client):
        """[CORRECTION] formatted messages must reach the agent unmodified."""
        correction_msg = (
            "[CORRECTION] The previous answer was incorrect.\n\n"
            "The correct figure is $147,713.\n\n"
            "Please revise your answer accordingly."
        )
        history = [
            {"role": "user", "content": "What is revenue?"},
            {"role": "assistant", "content": "Revenue is $142,000."},
        ]
        captured = {}

        def capture_and_respond(self, message, hist):
            captured["message"] = message
            captured["history"] = hist
            yield AgentEvent(type=EventType.TEXT_DELTA, data={"text": "Revised."})
            yield AgentEvent(type=EventType.DONE, data={})

        with patch("api.server.DocumentAgent") as MockAgent:
            MockAgent.return_value.run = capture_and_respond.__get__(MockAgent.return_value)
            client.post("/api/chat", json={"message": correction_msg, "history": history})

        assert captured["message"] == correction_msg
        assert len(captured["history"]) == 2
        assert captured["history"][1]["content"] == "Revenue is $142,000."

    def test_each_sse_event_is_valid_json(self, client):
        """Every data: line in the stream must be parseable JSON."""
        events_to_emit = [
            AgentEvent(type=EventType.TOOL_CALL,   data={"tool": "list_documents", "inputs": {}}),
            AgentEvent(type=EventType.TOOL_RESULT,  data={"tool": "list_documents", "result": {}}),
            AgentEvent(type=EventType.TEXT_DELTA,   data={"text": "Answer text."}),
            AgentEvent(type=EventType.DONE,         data={}),
        ]
        with patch("api.server.DocumentAgent") as MockAgent:
            MockAgent.return_value.run = _make_events(*events_to_emit).__get__(
                MockAgent.return_value
            )
            res = client.post("/api/chat", json={"message": "Hi", "history": []})

        data_lines = [
            line[6:] for line in res.content.decode().split("\n")
            if line.startswith("data: ")
        ]
        assert len(data_lines) == 4
        for line in data_lines:
            parsed = json.loads(line)   # raises if invalid
            assert "type" in parsed
            assert "data" in parsed
