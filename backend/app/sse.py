"""Server-Sent Events framing: one agent trace event -> one SSE message."""

import json


def format_sse(event: dict) -> str:
    event_type = event.get("type", "message")
    data = json.dumps(event, ensure_ascii=False)
    return f"event: {event_type}\ndata: {data}\n\n"
