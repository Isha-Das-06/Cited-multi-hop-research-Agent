"""Thin async wrapper over the Anthropic API: plain completions, lenient
JSON-mode completions, and token streaming."""

import json
from typing import AsyncIterator

from anthropic import AsyncAnthropic

from ..config import get_settings

_client: AsyncAnthropic | None = None


def get_client() -> AsyncAnthropic:
    global _client
    if _client is None:
        _client = AsyncAnthropic(api_key=get_settings().anthropic_api_key)
    return _client


async def complete(
    prompt: str,
    system: str | None = None,
    model: str | None = None,
    max_tokens: int = 1024,
) -> str:
    client = get_client()
    kwargs: dict = {
        "model": model or get_settings().synthesis_model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system
    resp = await client.messages.create(**kwargs)
    return "".join(block.text for block in resp.content if block.type == "text")


def parse_json_lenient(text: str):
    """Extract the first JSON value from a model reply, tolerating code fences
    and surrounding prose."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        raise ValueError(f"no JSON found in model output: {text[:200]!r}")
    value, _ = json.JSONDecoder().raw_decode(text[min(starts):])
    return value


async def complete_json(
    prompt: str,
    system: str | None = None,
    model: str | None = None,
    max_tokens: int = 1024,
):
    raw = await complete(prompt, system=system, model=model, max_tokens=max_tokens)
    return parse_json_lenient(raw)


async def stream_completion(
    prompt: str,
    system: str | None = None,
    model: str | None = None,
    max_tokens: int = 2048,
) -> AsyncIterator[str]:
    client = get_client()
    kwargs: dict = {
        "model": model or get_settings().synthesis_model,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if system:
        kwargs["system"] = system
    async with client.messages.stream(**kwargs) as stream:
        async for delta in stream.text_stream:
            yield delta
