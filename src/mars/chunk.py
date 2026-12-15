"""Recursive character chunking (same idea as LangChain's RecursiveCharacterTextSplitter,
without the dependency)."""
from __future__ import annotations

_SEPS = ["\n\n", "\n", ". ", " ", ""]


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    """Split into pieces of at most `size` chars, losslessly (separators stay attached)."""
    if len(text) <= size:
        return [text]
    for i, sep in enumerate(seps):
        if sep == "":
            return [text[j:j + size] for j in range(0, len(text), size)]
        if sep in text:
            parts = text.split(sep)
            parts = [p + sep for p in parts[:-1]] + [parts[-1]]
            out: list[str] = []
            for p in parts:
                out.extend(_split(p, size, seps[i + 1:]))
            return out
    return [text]


def chunk_text(text: str, size: int = 1250, overlap: int = 250) -> list[str]:
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("need size > 0 and 0 <= overlap < size")
    text = text.strip()
    if not text:
        return []
    pieces = [p for p in _split(text, size, _SEPS) if p.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for p in pieces:
        if cur and cur_len + len(p) > size:
            chunks.append("".join(cur).strip())
            while cur and (cur_len > overlap or cur_len + len(p) > size):
                cur_len -= len(cur.pop(0))
        cur.append(p)
        cur_len += len(p)
    if cur and "".join(cur).strip():
        tail = "".join(cur).strip()
        if not chunks or tail not in chunks[-1]:
            chunks.append(tail)
    return chunks
