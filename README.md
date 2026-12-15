# MARS: automated metadata generation

Turns a **PDF, DOCX or TXT** file into a structured metadata record (title, authors, keywords, summary,
language, word count, page count) with a command line and an optional web UI.

Two backends:

| Backend | Needs | What you get |
|---|---|---|
| `offline` (default) | nothing, no network | heuristic title / authors / keywords / extractive summary / language |
| `gemini` | your own `GOOGLE_API_KEY` env var, `pip install ".[gemini]"` | adds LLM summary, `document_type`, `topics`; overrides offline fields when the LLM returns them |

> **Status:** the offline backend and all extraction/chunking/retrieval code are tested (CI). The Gemini path is
> tested only against a fake LLM; it has **not** been run against the live API or scored for quality, because that needs
> a key. See [Validation](#validation) and [Limits](#limits).

## Install and run

```bash
git clone https://github.com/yogo8347/automated-metadata-generation-system
cd automated-metadata-generation-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install .                                          # core: pymupdf + python-docx only
mars extract sample_docs/sample.pdf                    # JSON on stdout, warnings on stderr
mars extract a.pdf b.docx --out-dir out                # writes out/a.metadata.json ...
```

Optional extras: `pip install ".[ocr]"` (also install the Tesseract program), `".[gemini]"`, `".[ui]"`.

```bash
export GOOGLE_API_KEY=...      # PowerShell: $env:GOOGLE_API_KEY="..."   (never commit it; .env is git-ignored)
mars extract report.pdf --backend gemini
mars serve                      # local web UI on http://127.0.0.1:7860 ; add --share only if you want a public link
```

Model name defaults to `gemini-2.5-flash`; override with `MARS_MODEL`.

### Output

```json
{"source_file": "sample.pdf", "file_type": "pdf", "title": "...", "authors": ["..."], "keywords": ["..."],
 "summary": "...", "language": "en", "document_type": null, "topics": [],
 "word_count": 812, "page_count": 3, "extraction": {"ocr_pages": []},
 "generator": {"backend": "offline", "model": null, "field_sources": {"title": "...", "authors": "byline"}},
 "warnings": []}
```

`word_count` is always computed from the extracted text (never asked of an LLM). `field_sources` says where each field
came from. **Read `warnings`**: scanned pages without OCR, non-UTF-8 text, near-empty extraction.

### Errors you will see (exit code 1, one line)

missing file · empty file · unsupported type (legacy `.doc` must be saved as `.docx`) · corrupt or password-protected
file · `GOOGLE_API_KEY` not set · Gemini call failing after retries (rate-limit errors are retried with backoff,
then reported, not silently replaced as the old notebook did).

## How it works

1. **Extract**: TXT (UTF-8, falls back to Windows-1252 with a warning), DOCX (paragraphs + tables + document
   properties), PDF (PyMuPDF; a page is OCR'd only if it has <200 characters of text *and* images, and Tesseract exists;
   document properties and the largest-font line on page 1 are used as title hints; junk properties like `(anonymous)` are ignored).
2. **Offline metadata**: heuristics (title, byline parsing, frequency keywords with bigram boost, extractive summary).
3. **Gemini backend (optional)**: chunk (1250 chars, 250 overlap) → if the text is longer than ~12k characters, summarise in
   batches, have the LLM write three questions from the *actual* summaries, retrieve evidence with BM25 (chunk 0 is always
   included because titles/authors live at the start) → one JSON-schema prompt → parse and type-check → merge over the offline
   fields. Invalid JSON is retried once, then falls back to offline fields with a warning.

## Validation

Everything below is reproducible: `python eval/run_eval.py` (seeded). 

**What the original README claimed vs. what the code did** (found by reading the notebook and its saved outputs):

| Claim | Reality in the original notebook |
|---|---|
| RAG queries are generated from the combined summaries | The combined-cell prompt was not an f-string, so the LLM received the literal text `{combined_summaries}` and invented questions from nothing. (Only the Gradio cell had it right.) |
| Up to 200 concurrent calls; Gemini 2.0 Flash | Cell 5/6 use 50 and `gemini-2.0-flash`; the UI cell uses `gemini-1.5-flash`. |
| OCR only where `ocr_fallback_threshold` says so | Only the UI cell had the threshold; cells 4/6 OCR every embedded image (icons included) and the text says so. |
| `from metadata_generation import generate_metadata_from_file` | A notebook cannot be imported; this never worked. `sample_docs/` also did not exist. |
| Robust to API limits | The saved output shows a 429 quota error; failed chunks became the string `Error summarizing chunk N.` and the pipeline carried on to emit metadata anyway. |
| Word count in metadata | Computed in code, then the prompt asked the LLM to *sum LLM-reported per-chunk word counts* instead. The UI also returned a Python `set` on error (not JSON-serialisable). |
| "Structured JSON output … strictly adhere to the specified structure" | No structure was ever specified; keys were whatever the model invented (the saved output has `relevant_excerpts`, `units_covered`...). |
| Accuracy | The README reported no metric at all, and no ground truth existed. |

**Offline backend on synthetic documents with known ground truth** (120 held-out test documents, 40 each of
TXT/DOCX/PDF; 95% bootstrap CIs; settings chosen on a separate dev set with disjoint vocabulary and names, test scored once):

| Metric | Result | Simple baseline |
|---|---|---|
| Title exact match | 98.3% [95.8, 100] | first line: 98.3% (identical) |
| Authors precision / recall / F1 | 0.972 / 0.976 / 0.974 (F1 CI [0.946, 0.991]) | predict no authors: F1 0 |
| Keyword recall (planted phrases, word level) | 100% [100, 100] | top-8 unigrams: 96.9% [95.0, 98.6] |
| Word-count relative error | TXT 0%, DOCX 0%, PDF mean 0.72% (max 1.16%, footer page numbers) | n/a |

**Read these honestly:** the synthetic set is clean and templated, the keyword "truth" is phrases the generator repeats
verbatim, and the title baseline ties. The set is saturated and cannot separate good from mediocre; it proves the code
works on well-formed inputs and catches regressions, **not** that accuracy on real documents is ~98%. Real-world
accuracy of the offline heuristics and of the Gemini backend is **unmeasured**. On the one real file in the repo
(`Problem_Statement.pdf`) the offline backend gets the title right and finds no authors (correct, there are none).


Not checked: scanned-PDF OCR quality (Tesseract not available in the test environment; the no-OCR warning path is tested),
the embedding-based retrieval of the original (replaced by BM25, which needs no model download), live Gemini calls.

## Limits

- Authors are found only from a byline-like line near the top or document properties; affiliations, "et al.", or names in
  unusual layouts are missed. Titles on cover pages with logos/dates can be wrong.
- Language detection is English-vs-unknown only.
- Gemini free tier: ~15 requests/minute; batching keeps calls low (~1 per 12k characters), but very large documents may still hit quota and will then fail with a clear error.
- Text sent to Gemini leaves your machine; use `offline` for confidential documents.
- Legacy `.doc`, images, and non-text PDFs without Tesseract are not supported.

## Development

```bash
pip install -e ".[dev]" && pytest -q && python eval/run_eval.py
```

`metadata_generation.ipynb` is the original notebook, kept for history (see the banner in its first cell).
`skills/mars-metadata/SKILL.md` describes the tool for agent runtimes. Python 3.10+. MIT licensed.
