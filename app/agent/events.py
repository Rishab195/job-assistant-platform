"""Per-request capture of which tools the agent invoked (for the UI)."""

from __future__ import annotations

import contextvars

tool_events: contextvars.ContextVar[list[dict] | None] = contextvars.ContextVar(
    "tool_events", default=None
)


def record(tool: str, status: str = "ok", detail: str = "") -> None:
    events = tool_events.get()
    if events is not None:
        events.append(
            {
                "tool": tool,
                "status": status,
                "detail": (detail or "")[:300],
            }
        )
