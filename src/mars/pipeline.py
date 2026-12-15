"""End-to-end pipeline: extract -> chunk -> (LLM) summarize -> retrieve -> metadata."""
from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

from . import offline
from .chunk import chunk_text
from .extract import Extraction, MarsError, extract_text
from .llm import LLM
from .retrieve import retrieve

LLM_FIELDS = ("title", "authors", "document_type", "topics", "keywords", "summary", "language")

SCHEMA_HINT = """{
  "title": "string or null",
  "authors": ["list of author names exactly as written in the text; [] if none are stated"],
  "document_type": "e.g. research paper, textbook chapter, report, letter, ...",
  "topics": ["3-6 high level topics"],
  "keywords": ["5-10 keywords or key phrases"],
  "summary": "3-5 sentence summary",
  "language": "ISO 639-1 code"
}"""

BATCH_CHARS = 12000


def parse_llm_json(raw: str) -> dict:
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        raise ValueError("no JSON object in LLM output")
    return json.loads(s[i:j + 1])


def clean_llm_fields(d: dict) -> tuple[dict, list[str]]:
    """Keep only expected fields with expected types; return (clean, problems)."""
    out, problems = {}, []
    for k in LLM_FIELDS:
        v = d.get(k)
        if k in ("authors", "topics", "keywords"):
            if isinstance(v, list) and all(isinstance(x, str) for x in v):
                out[k] = [x.strip() for x in v if x.strip()]
            elif v is not None:
                problems.append(f"'{k}' should be a list of strings")
        elif isinstance(v, str) and v.strip():
            out[k] = v.strip()
        elif v is not None and not isinstance(v, str):
            problems.append(f"'{k}' should be a string")
    return out, problems


def _batches(chunks: list[str], max_chars: int = BATCH_CHARS) -> list[str]:
    out, cur, n = [], [], 0
    for c in chunks:
        if cur and n + len(c) > max_chars:
            out.append("\n\n".join(cur)); cur, n = [], 0
        cur.append(c); n += len(c)
    if cur:
        out.append("\n\n".join(cur))
    return out


def _summaries(llm: LLM, chunks: list[str], workers: int) -> list[str]:
    batches = _batches(chunks)
    prompt = ("Summarise the following part of a document in 2-3 sentences. Keep any title, author names, "
              "dates, organisations and defined terms exactly as written.\n\n---\n{}\n---")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        return list(ex.map(lambda b: llm.generate(prompt.format(b)), batches))


def _llm_metadata(llm: LLM, ex: Extraction, chunks: list[str], k: int, workers: int, warnings: list[str]) -> dict:
    # Short documents fit in one call: no summarisation or retrieval needed.
    if len("\n\n".join(chunks)) <= BATCH_CHARS:
        overview, evidence = "(document is short; full text below)", "\n\n".join(chunks)
    else:
        sums = _summaries(llm, chunks, workers)
        overview = "\n".join(sums)
        # NB: the original notebook sent the literal text "{combined_summaries}" here (missing f-prefix).
        q = llm.generate(
            "Below are summaries of consecutive parts of a document. Write exactly three short search "
            "questions whose answers (title, authors, topic, purpose, key findings) are what a metadata "
            "record needs. Output only the questions, one per line.\n\n" + overview)
        queries = [l.strip(" -*0123456789.") for l in q.splitlines() if l.strip()][:3]
        idx = retrieve(chunks, queries or ["title authors abstract topic"], k=k)
        evidence = "\n\n".join(chunks[i] for i in idx)
    prompt = (
        "You are a careful metadata librarian. Using ONLY the information below, return one JSON object "
        f"with exactly this structure (no other text):\n{SCHEMA_HINT}\nIf something is not stated, use null or [] "
        "- do not invent author names.\n\n"
        f"=== OVERVIEW ===\n{overview}\n\n=== EXCERPTS ===\n{evidence}\n")
    for attempt in (1, 2):
        raw = llm.generate(prompt)
        try:
            fields, problems = clean_llm_fields(parse_llm_json(raw))
            if problems:
                warnings.append("LLM output issues: " + "; ".join(problems))
            return fields
        except (ValueError, json.JSONDecodeError) as e:
            if attempt == 2:
                warnings.append(f"LLM did not return valid JSON twice ({e}); using offline fields only.")
    return {}


def generate_metadata(path: str, backend: str = "offline", llm: LLM | None = None, ocr: bool = True,
                      k: int = 3, workers: int = 4) -> dict:
    ex = extract_text(path, ocr=ocr)
    warnings = list(ex.warnings)
    if ex.ocr_pages:
        warnings.append(f"{len(ex.ocr_pages)} page(s) were OCR'd; title/author guesses from OCR text are less reliable.")
    base = offline.extract_metadata(ex)
    meta = {k_: base[k_] for k_ in ("title", "authors", "keywords", "summary", "language")}
    sources = dict(base["field_sources"])
    model = None
    if backend == "gemini" or llm is not None:
        if llm is None:
            from .llm import GeminiLLM
            llm = GeminiLLM()
        model = llm.name
        chunks = chunk_text(ex.text)
        if not chunks:
            warnings.append("No text to send to the LLM; offline fields only.")
        else:
            got = _llm_metadata(llm, ex, chunks, k, workers, warnings)
            for f, v in got.items():
                if f in meta:
                    if v not in (None, "", []):
                        meta[f] = v; sources[f] = f"llm:{model}"
                else:
                    meta[f] = v
            if got.get("authors") == [] and meta.get("authors") and sources.get("authors") == "byline":
                pass
    meta.setdefault("document_type", None)
    meta.setdefault("topics", [])
    return {
        "source_file": os.path.basename(path),
        "file_type": ex.file_type,
        **meta,
        # Always computed, never asked of the LLM (the notebook asked the LLM to sum per-chunk word counts).
        "word_count": len(ex.text.split()),
        "page_count": ex.page_count,
        "extraction": {"ocr_pages": ex.ocr_pages},
        "generator": {"backend": "gemini" if model else "offline", "model": model, "field_sources": sources},
        "warnings": warnings,
    }
