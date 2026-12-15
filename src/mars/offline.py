"""Offline, no-LLM metadata extraction. Used as the default backend and as the fallback /
baseline for the LLM backend. Heuristics only: it is honest about returning nothing
(empty author list, None title) rather than guessing wildly."""
from __future__ import annotations

import re
from collections import Counter

from .extract import Extraction
from .text import STOPWORDS

TOKEN = re.compile(r"[A-Za-z][A-Za-z\-']+")
NAME_TOKEN = re.compile(r"^(?:[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*|[A-Z]\.)$")
JUNK_TITLES = re.compile(r"^\(?(untitled|anonymous|unknown|microsoft word|document\d*|slide \d+|title)\)?\s*$|^microsoft word", re.I)
SKIP_LINE = re.compile(r"^(abstract|keywords?|introduction|contents|table of contents|date|received|accepted|page \d+|\d+)\b", re.I)
DATE_LINE = re.compile(r"\b(19|20)\d{2}\b|\b(january|february|march|april|may|june|july|august|september|october|november|december)\b", re.I)
PARAMS = {"n_keywords": 8, "min_bigram": 2, "bigram_weight": 1.5, "summary_sentences": 3}


def _lines(text: str, limit: int = 40) -> list[str]:
    return [l.strip() for l in text.splitlines() if l.strip()][:limit]


def _is_name(s: str) -> bool:
    toks = s.split()
    return 2 <= len(toks) <= 4 and all(NAME_TOKEN.match(t) for t in toks)


def parse_author_line(line: str) -> list[str]:
    """Return names if the whole line looks like an author list, else []."""
    s = re.sub(r"^(by|authors?|written by)\s*[:\-]?\s*", "", line.strip(), flags=re.I)
    if len(s) > 140 or DATE_LINE.search(s) or "@" in s:
        return []
    parts = [p.strip() for p in re.split(r",|;|&|\band\b", s) if p.strip()]
    if 1 <= len(parts) <= 8 and all(_is_name(p) for p in parts):
        return parts
    return []


def guess_title(ex: Extraction) -> tuple[str | None, str]:
    h = ex.title_hint
    if h and 3 <= len(h) <= 200 and not JUNK_TITLES.match(h) and not re.search(r"\.(pdf|docx?|txt)$", h, re.I):
        return re.sub(r"\s+", " ", h), "document properties/layout"
    for line in _lines(ex.text, 12):
        w = len(line.split())
        if 2 <= w <= 25 and not SKIP_LINE.match(line) and not line.endswith(".") and not parse_author_line(line) and not DATE_LINE.search(line):
            return line, "first plausible line"
    return None, "none"


def guess_authors(ex: Extraction, title: str | None) -> tuple[list[str], str]:
    lines = _lines(ex.text, 25)
    start = 0
    first_line = lines[0] if lines else None
    if title:
        for i, l in enumerate(lines):
            if l in title or title in l:
                start = i + 1
                break
    for l in lines[start:start + 8]:
        names = parse_author_line(l)
        # A title-cased first line is far more likely a title than a name list, unless it says "by ...".
        if names and l == first_line and not re.match(r"^(by|authors?)\b", l, re.I):
            continue
        if names:
            return names, "byline"
    if ex.author_hint:
        names = [a.strip() for a in re.split(r";|,|\band\b|&", ex.author_hint) if a.strip()]
        if names and all(len(n) < 60 for n in names):
            return names, "document properties"
    return [], "none"


def keywords(text: str, n: int | None = None, min_bigram: int | None = None, bigram_weight: float | None = None) -> list[str]:
    n = PARAMS["n_keywords"] if n is None else n
    min_bigram = PARAMS["min_bigram"] if min_bigram is None else min_bigram
    bw = PARAMS["bigram_weight"] if bigram_weight is None else bigram_weight
    toks = [t.lower() for t in TOKEN.findall(text)]
    uni = Counter(t for t in toks if t not in STOPWORDS and len(t) > 2)
    bi = Counter(
        f"{a} {b}" for a, b in zip(toks, toks[1:])
        if a not in STOPWORDS and b not in STOPWORDS and len(a) > 2 and len(b) > 2
    )
    cands = {w: c for w, c in uni.items()}
    for w, c in bi.items():
        if c >= min_bigram:
            cands[w] = c * bw
    out: list[str] = []
    for w, _ in sorted(cands.items(), key=lambda kv: (-kv[1], kv[0])):
        if " " not in w and any(w in o.split() for o in out):
            continue
        out.append(w)
        if len(out) == n:
            break
    return out


def summarize(text: str, kws: list[str], title: str | None, n: int | None = None, max_chars: int = 600) -> str:
    n = PARAMS["summary_sentences"] if n is None else n
    body = text if not title else text.replace(title, " ", 1)
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", body)) if 6 <= len(s.split()) <= 60]
    if not sents:
        return ""
    ks = Counter()
    for k in kws:
        for w in k.split():
            ks[w] += 1
    def score(s: str) -> float:
        ws = [w.lower() for w in TOKEN.findall(s)]
        return sum(ks[w] for w in ws) / (len(ws) ** 0.5 or 1)
    top = sorted(range(len(sents)), key=lambda i: -score(sents[i]))[:n]
    out = " ".join(sents[i] for i in sorted(top))
    return out if len(out) <= max_chars else out[: max_chars - 1].rsplit(" ", 1)[0] + "…"


def language(text: str) -> str:
    toks = [t.lower() for t in TOKEN.findall(text[:5000])]
    if len(toks) < 20:
        return "unknown"
    return "en" if sum(t in STOPWORDS for t in toks) / len(toks) > 0.2 else "unknown"


def extract_metadata(ex: Extraction) -> dict:
    title, tsrc = guess_title(ex)
    authors, asrc = guess_authors(ex, title)
    kws = keywords(ex.text)
    return {
        "title": title,
        "authors": authors,
        "keywords": kws,
        "summary": summarize(ex.text, kws, title),
        "language": language(ex.text),
        "field_sources": {"title": tsrc, "authors": asrc, "keywords": "frequency", "summary": "extractive"},
    }
