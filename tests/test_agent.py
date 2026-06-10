"""
Unit tests for the agent loop using a mocked Anthropic client.
No real API calls are made — the Anthropic SDK is fully patched.
"""
from unittest.mock import MagicMock, call, patch

import pytest

from agent.agent import DocumentAgent, MAX_ITERATIONS
from agent.models import EventType


# ── Helpers ───────────────────────────────────────────────────────────────────

def _text_block(text: str) -> MagicMock:
    block = MagicMock()
    block.type = "text"
    block.text = text
    return block


def _tool_block(name: str, inputs: dict, tool_id: str = "tool_1") -> MagicMock:
    block = MagicMock()
    block.type = "tool_use"
    block.name = name
    block.input = inputs
    block.id = tool_id
    return block


def _response(*blocks) -> MagicMock:
    resp = MagicMock()
    resp.content = list(blocks)
    return resp


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestDocumentAgentSimpleResponse:
    """Agent returns a text answer without any tool calls."""

    def test_emits_text_delta_and_done(self):
        agent = DocumentAgent(api_key="test-key")
        mock_resp = _response(_text_block("The March 12 meeting discussed webhooks."))

        with patch.object(agent.client.messages, "create", return_value=mock_resp):
            events = list(agent.run("What happened in the March 12 meeting?", []))

        types = [e.type for e in events]
        assert EventType.TEXT_DELTA in types
        assert EventType.DONE in types
        assert EventType.ERROR not in types

    def test_full_text_is_correct(self):
        agent = DocumentAgent(api_key="test-key")
        expected = "The meeting discussed webhooks and connection pool issues."
        mock_resp = _response(_text_block(expected))

        with patch.object(agent.client.messages, "create", return_value=mock_resp):
            events = list(agent.run("Summarise the March 12 meeting", []))

        text = "".join(e.data["text"] for e in events if e.type == EventType.TEXT_DELTA)
        assert text == expected

    def test_no_tool_events_emitted(self):
        agent = DocumentAgent(api_key="test-key")
        mock_resp = _response(_text_block("Simple answer"))

        with patch.object(agent.client.messages, "create", return_value=mock_resp):
            events = list(agent.run("Hi", []))

        assert not any(e.type in (EventType.TOOL_CALL, EventType.TOOL_RESULT) for e in events)


class TestDocumentAgentToolUse:
    """Agent calls one or more tools, then produces a final answer."""

    def test_emits_tool_call_then_result_then_text(self):
        agent = DocumentAgent(api_key="test-key")
        tool_resp = _response(_tool_block("list_documents", {}, "t1"))
        final_resp = _response(_text_block("You have 5 documents."))

        with patch.object(
            agent.client.messages, "create", side_effect=[tool_resp, final_resp]
        ):
            events = list(agent.run("What documents do I have?", []))

        types = [e.type for e in events]
        assert EventType.TOOL_CALL in types
        assert EventType.TOOL_RESULT in types
        assert EventType.TEXT_DELTA in types
        assert EventType.DONE in types
        # Order: tool_call < tool_result < text_delta < done
        assert types.index(EventType.TOOL_CALL) < types.index(EventType.TOOL_RESULT)
        assert types.index(EventType.TOOL_RESULT) < types.index(EventType.TEXT_DELTA)

    def test_tool_call_event_has_correct_tool_name_and_inputs(self):
        agent = DocumentAgent(api_key="test-key")
        inputs = {"filename": "meetings.md"}
        tool_resp = _response(_tool_block("read_document", inputs, "t2"))
        final_resp = _response(_text_block("Here are the meeting notes."))

        with patch.object(
            agent.client.messages, "create", side_effect=[tool_resp, final_resp]
        ):
            events = list(agent.run("Read the meetings file", []))

        tc = next(e for e in events if e.type == EventType.TOOL_CALL)
        assert tc.data["tool"] == "read_document"
        assert tc.data["inputs"] == inputs

    def test_tool_result_event_contains_actual_result(self):
        """The tool result data should be a non-empty dict from the real tool."""
        agent = DocumentAgent(api_key="test-key")
        tool_resp = _response(_tool_block("list_documents", {}, "t3"))
        final_resp = _response(_text_block("Done."))

        with patch.object(
            agent.client.messages, "create", side_effect=[tool_resp, final_resp]
        ):
            events = list(agent.run("List files", []))

        tr = next(e for e in events if e.type == EventType.TOOL_RESULT)
        assert "documents" in tr.data["result"]
        assert tr.data["result"]["count"] == 5

    def test_multiple_tool_calls_in_sequence(self):
        agent = DocumentAgent(api_key="test-key")
        step1 = _response(_tool_block("list_documents", {}, "t4"))
        step2 = _response(_tool_block("read_document", {"filename": "emails.txt"}, "t5"))
        step3 = _response(_text_block("Cross-document answer."))

        with patch.object(
            agent.client.messages, "create", side_effect=[step1, step2, step3]
        ):
            events = list(agent.run("Compare emails and documents", []))

        tool_calls = [e for e in events if e.type == EventType.TOOL_CALL]
        assert len(tool_calls) == 2
        assert tool_calls[0].data["tool"] == "list_documents"
        assert tool_calls[1].data["tool"] == "read_document"

    def test_api_called_correct_number_of_times(self):
        agent = DocumentAgent(api_key="test-key")
        tool_resp = _response(_tool_block("list_documents", {}, "t6"))
        final_resp = _response(_text_block("Done."))

        with patch.object(
            agent.client.messages, "create", side_effect=[tool_resp, final_resp]
        ) as mock_create:
            list(agent.run("List files", []))

        assert mock_create.call_count == 2


class TestDocumentAgentHistory:
    """Conversation history is forwarded correctly to the API."""

    def test_history_prepended_to_messages(self):
        agent = DocumentAgent(api_key="test-key")
        final_resp = _response(_text_block("Follow-up answer."))
        history = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
        ]

        with patch.object(
            agent.client.messages, "create", return_value=final_resp
        ) as mock_create:
            list(agent.run("Second question", history))

        messages_sent = mock_create.call_args.kwargs["messages"]
        assert messages_sent[0] == {"role": "user", "content": "First question"}
        assert messages_sent[1] == {"role": "assistant", "content": "First answer"}
        assert messages_sent[2] == {"role": "user", "content": "Second question"}

    def test_empty_history_is_fine(self):
        agent = DocumentAgent(api_key="test-key")
        final_resp = _response(_text_block("Answer."))

        with patch.object(agent.client.messages, "create", return_value=final_resp) as mock_create:
            list(agent.run("Question", []))

        messages_sent = mock_create.call_args.kwargs["messages"]
        assert len(messages_sent) == 1
        assert messages_sent[0]["content"] == "Question"


class TestDocumentAgentGuards:
    """Safety and edge-case guards."""

    def test_max_iterations_stops_infinite_loop(self):
        agent = DocumentAgent(api_key="test-key")
        loop_resp = _response(_tool_block("list_documents", {}, "t_loop"))

        with patch.object(agent.client.messages, "create", return_value=loop_resp):
            events = list(agent.run("Cause a loop", []))

        error_events = [e for e in events if e.type == EventType.ERROR]
        assert len(error_events) == 1
        assert str(MAX_ITERATIONS) in error_events[0].data["message"]

    def test_unknown_tool_returns_error_result(self):
        """dispatch() should return an error dict, not raise, for unknown tools."""
        from agent.tools import dispatch
        result = dispatch("unknown_tool_xyz", {})
        assert "error" in result

    def test_system_prompt_is_sent(self):
        agent = DocumentAgent(api_key="test-key")
        final_resp = _response(_text_block("Answer."))

        with patch.object(
            agent.client.messages, "create", return_value=final_resp
        ) as mock_create:
            list(agent.run("Hi", []))

        call_kwargs = mock_create.call_args.kwargs
        assert "system" in call_kwargs
        assert len(call_kwargs["system"]) > 0

    def test_tool_definitions_are_passed(self):
        agent = DocumentAgent(api_key="test-key")
        final_resp = _response(_text_block("Answer."))

        with patch.object(
            agent.client.messages, "create", return_value=final_resp
        ) as mock_create:
            list(agent.run("Hi", []))

        tools_sent = mock_create.call_args.kwargs["tools"]
        tool_names = {t["name"] for t in tools_sent}
        assert tool_names == {"list_documents", "read_document", "search_document", "analyze_csv"}


class TestDocumentAgentParallelToolUse:
    """Claude can return multiple tool_use blocks in a single response (parallel calls)."""

    def test_all_parallel_tools_are_executed(self):
        agent = DocumentAgent(api_key="test-key")
        # Both tool_use blocks arrive in one response
        parallel_resp = _response(
            _tool_block("list_documents", {}, "t1"),
            _tool_block("read_document", {"filename": "emails.txt"}, "t2"),
        )
        final_resp = _response(_text_block("Cross-document answer."))

        with patch.object(
            agent.client.messages, "create", side_effect=[parallel_resp, final_resp]
        ):
            events = list(agent.run("Check both", []))

        tool_calls = [e for e in events if e.type == EventType.TOOL_CALL]
        assert len(tool_calls) == 2
        names = {e.data["tool"] for e in tool_calls}
        assert names == {"list_documents", "read_document"}

    def test_all_parallel_results_sent_back_together(self):
        """Both tool results must be present in the next API call's user message."""
        agent = DocumentAgent(api_key="test-key")
        parallel_resp = _response(
            _tool_block("list_documents", {}, "t1"),
            _tool_block("list_documents", {}, "t2"),
        )
        final_resp = _response(_text_block("Done."))

        with patch.object(
            agent.client.messages, "create", side_effect=[parallel_resp, final_resp]
        ) as mock_create:
            list(agent.run("Double check", []))

        second_call_msgs = mock_create.call_args_list[1].kwargs["messages"]
        last_user_content = second_call_msgs[-1]["content"]
        tool_results = [b for b in last_user_content if b.get("type") == "tool_result"]
        assert len(tool_results) == 2

    def test_tool_result_events_emitted_for_each_parallel_tool(self):
        agent = DocumentAgent(api_key="test-key")
        parallel_resp = _response(
            _tool_block("list_documents", {}, "t1"),
            _tool_block("search_document", {"filename": "meetings.md", "query": "March"}, "t2"),
        )
        final_resp = _response(_text_block("Answer."))

        with patch.object(
            agent.client.messages, "create", side_effect=[parallel_resp, final_resp]
        ):
            events = list(agent.run("Search meetings", []))

        result_events = [e for e in events if e.type == EventType.TOOL_RESULT]
        assert len(result_events) == 2


class TestDocumentAgentMixedResponse:
    """Claude may emit text blocks alongside tool_use blocks in one response."""

    def test_text_before_tool_use_is_streamed(self):
        agent = DocumentAgent(api_key="test-key")
        # Claude thinks out loud before calling a tool
        mixed_resp = _response(
            _text_block("Let me check the documents first."),
            _tool_block("list_documents", {}, "t1"),
        )
        final_resp = _response(_text_block("Here is the answer."))

        with patch.object(
            agent.client.messages, "create", side_effect=[mixed_resp, final_resp]
        ):
            events = list(agent.run("What files are there?", []))

        text_events = [e for e in events if e.type == EventType.TEXT_DELTA]
        full_text = "".join(e.data["text"] for e in text_events)
        # Both the intermediate commentary and final answer are present
        assert "Let me check" in full_text
        assert "Here is the answer" in full_text

    def test_tool_still_executes_when_mixed_with_text(self):
        agent = DocumentAgent(api_key="test-key")
        mixed_resp = _response(
            _text_block("Checking now."),
            _tool_block("list_documents", {}, "t1"),
        )
        final_resp = _response(_text_block("Done."))

        with patch.object(
            agent.client.messages, "create", side_effect=[mixed_resp, final_resp]
        ):
            events = list(agent.run("List files", []))

        assert any(e.type == EventType.TOOL_CALL for e in events)
        assert any(e.type == EventType.TOOL_RESULT for e in events)


class TestDocumentAgentCorrectionFlow:
    """Correction messages (prefixed with [CORRECTION]) are treated as normal
    user messages — the agent re-verifies and revises its answer."""

    def test_correction_message_triggers_new_agent_run(self):
        agent = DocumentAgent(api_key="test-key")
        correction = (
            "[CORRECTION] The previous answer was incorrect.\n\n"
            "The correct figure is $147,713.\n\n"
            "Please revise your answer accordingly."
        )
        history = [
            {"role": "user", "content": "What is the total revenue?"},
            {"role": "assistant", "content": "Revenue is $142,000."},
        ]
        final_resp = _response(_text_block("Thank you for the correction. The revenue is $147,713."))

        with patch.object(agent.client.messages, "create", return_value=final_resp) as mock_create:
            events = list(agent.run(correction, history))

        # Agent ran and produced a revised answer
        text_events = [e for e in events if e.type == EventType.TEXT_DELTA]
        assert len(text_events) > 0
        assert EventType.DONE in [e.type for e in events]

    def test_correction_history_context_is_preserved(self):
        """The agent receives the full prior conversation including the correction."""
        agent = DocumentAgent(api_key="test-key")
        correction = "[CORRECTION] The correct answer is 42."
        history = [
            {"role": "user", "content": "Original question"},
            {"role": "assistant", "content": "Wrong answer"},
        ]
        final_resp = _response(_text_block("Revised answer: 42."))

        with patch.object(
            agent.client.messages, "create", return_value=final_resp
        ) as mock_create:
            list(agent.run(correction, history))

        msgs = mock_create.call_args.kwargs["messages"]
        # history (2) + correction (1) = 3 messages
        assert len(msgs) == 3
        assert msgs[0]["content"] == "Original question"
        assert msgs[1]["content"] == "Wrong answer"
        assert msgs[2]["content"] == correction

    def test_correction_can_trigger_tool_calls(self):
        """After a correction, agent may re-read documents to verify."""
        agent = DocumentAgent(api_key="test-key")
        correction = "[CORRECTION] Please re-check the CSV for the actual figure."
        tool_resp = _response(_tool_block("analyze_csv", {"filename": "sales-q1.csv"}, "t1"))
        final_resp = _response(_text_block("After re-checking, confirmed revenue is $29,967."))

        with patch.object(
            agent.client.messages, "create", side_effect=[tool_resp, final_resp]
        ):
            events = list(agent.run(correction, []))

        assert any(e.type == EventType.TOOL_CALL for e in events)
        assert any(e.type == EventType.DONE for e in events)
