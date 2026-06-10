from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel


class EventType(str, Enum):
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    TEXT_DELTA = "text_delta"
    DONE = "done"
    ERROR = "error"


class AgentEvent(BaseModel):
    type: EventType
    data: dict[str, Any]
