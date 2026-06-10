from __future__ import annotations

import json
from collections.abc import Iterator

import anthropic

from .models import AgentEvent, EventType
from .tools import TOOL_DEFINITIONS, dispatch

MAX_ITERATIONS = 10

SYSTEM_PROMPT = """You are a Document Agent — an expert analyst that answers questions by \
reading and reasoning over a collection of documents.

Available tools:
- list_documents   — discover what files are in the collection
- read_document    — read the full text of any file
- search_document  — keyword search within a file (returns matching lines + line numbers)
- analyze_csv      — structured analysis of CSV files with automatic data cleaning

Approach:
1. If you don't yet know which documents are available, call list_documents first.
2. For questions spanning multiple files, read or search each relevant file before answering.
3. For CSV data, prefer analyze_csv over read_document — it handles messy data and computes aggregates.
4. Always cite specific details (dates, numbers, names) from the documents in your answer.
5. If the data has quality issues (missing fields, inconsistent formats), mention them explicitly.
6. When comparing numbers across documents, note any discrepancies and explain likely causes.
"""


class DocumentAgent:
    """
    Stateless agent that runs an agentic loop over a user question.

    Call run() to get an iterator of AgentEvents. The caller is responsible for
    maintaining and passing conversation history between turns.
    """

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-6") -> None:
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def run(
        self,
        user_message: str,
        history: list[dict],
    ) -> Iterator[AgentEvent]:
        """
        Yields AgentEvents until the agent produces a final text answer or hits an error.

        history should be a list of {"role": "user"|"assistant", "content": str} dicts
        representing prior conversation turns (text only — tool details are not needed).
        """
        messages: list[dict] = list(history) + [{"role": "user", "content": user_message}]

        for iteration in range(MAX_ITERATIONS):
            response = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                system=SYSTEM_PROMPT,
                tools=TOOL_DEFINITIONS,
                messages=messages,
            )

            tool_uses = []
            for block in response.content:
                if block.type == "text":
                    yield AgentEvent(type=EventType.TEXT_DELTA, data={"text": block.text})
                elif block.type == "tool_use":
                    tool_uses.append(block)

            # No tool calls → final answer delivered
            if not tool_uses:
                yield AgentEvent(type=EventType.DONE, data={})
                return

            # Execute each tool and collect results
            tool_results = []
            for tu in tool_uses:
                yield AgentEvent(
                    type=EventType.TOOL_CALL,
                    data={"tool": tu.name, "inputs": tu.input},
                )

                result = dispatch(tu.name, tu.input)

                yield AgentEvent(
                    type=EventType.TOOL_RESULT,
                    data={"tool": tu.name, "result": result},
                )

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": json.dumps(result),
                    }
                )

            # Extend the conversation with the assistant's tool calls and our results
            messages.append({"role": "assistant", "content": response.content})
            messages.append({"role": "user", "content": tool_results})

        yield AgentEvent(
            type=EventType.ERROR,
            data={"message": f"Agent stopped after {MAX_ITERATIONS} iterations without a final answer."},
        )
