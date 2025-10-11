"""Sentence-aware sliding-window chunking.

Sentences are packed greedily into chunks of at most `max_words`; consecutive
chunks share `overlap_words` of trailing context so a fact straddling a chunk
boundary is retrievable from at least one side.
"""

import re

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]


def chunk_text(text: str, max_words: int = 220, overlap_words: int = 40) -> list[str]:
    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_words = 0

    for sentence in sentences:
        n = len(sentence.split())
        if current and current_words + n > max_words:
            chunks.append(" ".join(current))
            # carry trailing sentences forward as overlap
            carried: list[str] = []
            carried_words = 0
            for prev in reversed(current):
                pw = len(prev.split())
                if carried_words + pw > overlap_words:
                    break
                carried.insert(0, prev)
                carried_words += pw
            current = carried
            current_words = carried_words
        current.append(sentence)
        current_words += n

    if current:
        chunk = " ".join(current)
        # avoid emitting a pure-overlap duplicate of the previous chunk
        if not chunks or chunk not in chunks[-1]:
            chunks.append(chunk)
    return chunks
