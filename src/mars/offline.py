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


_MARKS = re.compile(r"[\d*\u2217\u2020\u2021\u00a7\u00b6#\u00b9\u00b2\u00b3\u2070-\u209f]+")
_INSTITUTION = {"university", "universit\u00e4t", "universit\u00e9", "institute", "institut", "department", "school", "college", "laboratory",
    "laboratories", "lab", "labs", "research", "center", "centre", "faculty", "group", "corporation", "inc", "ltd", "llc", "company",
    "hospital", "technology", "technologies", "sciences", "science", "engineering", "academy", "foundation", "division", "national",
    "polytechnic", "ai", "google", "microsoft", "amazon", "ibm", "apple", "meta", "nvidia", "mathematics", "physics", "statistics",
    "abstract", "keywords", "introduction", "email", "corresponding"}
_PARTICLES = {"van", "von", "de", "del", "der", "di", "da", "le", "la", "bin", "al", "dos", "den", "ter"}


def _name_token(t: str) -> bool:
    if t.lower().strip(".,") in _INSTITUTION:
        return False
    if len(t) == 2 and t[0].isupper() and t[1] == ".":
        return True
    if "\ufffd" in t or t.endswith(("'s", "\u2019s")):
        return False
    core = t.replace("-", "").replace("'", "").replace("\u2019", "")
    return len(core) >= 2 and core[0].isupper() and core.isalpha()


def _is_name(s: str) -> bool:
    toks = s.split()
    if not 2 <= len(toks) <= 5:
        return False
    body = [t for t in toks if t.lower() not in _PARTICLES]
    return all(_name_token(t) for t in body) and len(body) >= 2 and not (toks[0].lower() in _PARTICLES)


def parse_author_line(line: str) -> list[str]:
    """Return names if the whole line looks like an author list, else []."""
    s = re.sub(r"^(by|authors?|written by)\s*[:\-]?\s*", "", line.strip(), flags=re.I)
    if len(s) > 200 or DATE_LINE.search(s) or "@" in s:
        return []
    s = _MARKS.sub("", s)
    parts = [re.sub(r"\s+", " ", p).strip() for p in re.split(r",|;|&|\band\b|\u00b7|\|", s, flags=re.I) if p.strip()]
    if 1 <= len(parts) <= 12 and all(_is_name(p) for p in parts):
        return [p.title() if p.isupper() else p for p in parts]
    return []


def _looks_clean(line: str) -> bool:
    """Reject OCR noise / URLs / path-like lines as title candidates."""
    if "\ufffd" in line or "http" in line.lower() or "/" in line or "_" in line:
        return False
    letters = sum(c.isalpha() or c == " " for c in line)
    return letters / max(len(line), 1) >= 0.85


def _is_stop_line(l: str) -> bool:
    """A line that cannot be part of a title: author list, affiliation, email, abstract marker, date."""
    low = l.lower()
    names = parse_author_line(l)
    strong_names = bool(names) and (len(names) >= 2 or bool(_MARKS.search(l)) or bool(re.match(r"^(by|authors?)\b", l, re.I)))
    return bool(strong_names or SKIP_LINE.match(l) or "@" in l or DATE_LINE.search(l)
                or any(w.strip(".,:;*") in _INSTITUTION for w in low.split()) or re.match(r"^\W*(\d|[\u2217*\u2020])", l))


def _join_title(lines: list[str]) -> str:
    out = ""
    for l in lines:
        l = l.strip()
        out = (out + l) if out.endswith("-") else ((out + " " + l) if out else l)
    return re.sub(r"\s+", " ", out).strip()


def guess_title(ex: Extraction) -> tuple[str | None, str]:
    h = ex.title_hint
    if h:
        lines = []
        for l in h.split("\n"):
            if lines and _is_stop_line(l):
                break
            lines.append(l)
        t = _join_title(lines)
        if 3 <= len(t) <= 200 and _looks_clean(t) and not JUNK_TITLES.match(t) and not re.search(r"\.(pdf|docx?|txt)$", t, re.I):
            return t, "document properties/layout"
    cand = _lines(ex.text, 12)
    for i, line in enumerate(cand):
        w = len(line.split())
        if 2 <= w <= 25 and _looks_clean(line) and not SKIP_LINE.match(line) and not line.endswith(".") and not parse_author_line(line) and not DATE_LINE.search(line):
            lines = [line]
            # wrapped title: a long first line followed by a short continuation that is not an author/affiliation line
            for nxt in cand[i + 1:i + 3]:
                if len(lines[-1]) >= 40 and len(nxt.split()) <= 12 and _looks_clean(nxt) and not _is_stop_line(nxt) and not lines[-1].endswith((".", "?", "!")):
                    lines.append(nxt)
                else:
                    break
            return _join_title(lines), "first plausible line"
    return None, "none"


def guess_authors(ex: Extraction, title: str | None) -> tuple[list[str], str]:
    lines = _lines(ex.text, 40)
    first_line = lines[0] if lines else None
    start = 0
    if title:
        t = re.sub(r"\s+", " ", title).lower()
        i = 0
        while i < len(lines) and re.sub(r"\s+", " ", lines[i]).lower() in t:
            i += 1
        start = i
    found: list[str] = []
    for k, l in enumerate(lines[start:start + 25]):
        if re.match(r"^\W*(abstract|keywords?|introduction)\b", l, re.I):
            break
        names = parse_author_line(l)
        # A title-cased first line is far more likely a title than a name list, unless it says "by ...".
        if names and l == first_line and not re.match(r"^(by|authors?)\b", l, re.I):
            names = []
        if names:
            found.extend(n for n in names if n not in found)
    if found:
        return found, "byline"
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


_ABSTRACT = re.compile(r"(?:^|\n)\W*abstract\b[\s.:\u2014\u2013-]*(.+?)(?=\n\s*\n|\n\W*(?:keywords?|index terms|1\.?\s+introduction|introduction)\b|\Z)", re.I | re.S)


def find_abstract(text: str, max_chars: int = 1200) -> str | None:
    """The document's own abstract, if it has an 'Abstract' heading."""
    m = _ABSTRACT.search(text[:20000])
    if not m:
        return None
    a = re.sub(r"-\n(?=[a-z])", "", m.group(1))
    a = re.sub(r"\s+", " ", a).strip()
    if len(a.split()) < 25:
        return None
    return a if len(a) <= max_chars else a[:max_chars].rsplit(" ", 1)[0] + "\u2026"


def language(text: str) -> str:
    toks = [t.lower() for t in TOKEN.findall(text[:5000])]
    if len(toks) < 20:
        return "unknown"
    return "en" if sum(t in STOPWORDS for t in toks) / len(toks) > 0.2 else "unknown"


def extract_metadata(ex: Extraction) -> dict:
    title, tsrc = guess_title(ex)
    authors, asrc = guess_authors(ex, title)
    kws = keywords(ex.text)
    abstract = find_abstract(ex.text)
    return {
        "title": title,
        "authors": authors,
        "keywords": kws,
        "summary": abstract or summarize(ex.text, kws, title),
        "language": language(ex.text),
        "field_sources": {"title": tsrc, "authors": asrc, "keywords": "frequency", "summary": "abstract section" if abstract else "extractive"},
    }
