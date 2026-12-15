# MARS: automated metadata generation

Turns a **PDF, DOCX or TXT** file into a structured metadata record (title, authors, keywords, summary,
language, word count, page count) with a command line and an optional web UI.

Two backends:

| Backend | Needs | What you get |
|---|---|---|
| `offline` (default) | nothing, no network | heuristic title / authors / keywords / extractive summary / language |
| `gemini` | your own `GOOGLE_API_KEY` env var, `pip install ".[gemini]"` | adds LLM summary, `document_type`, `topics`; overrides offline fields when the LLM returns them |

> **Status:** the offline backend is scored on real arXiv papers (title exact match about 70%, author F1 about 0.57; see
> [Validation](#validation)) and all extraction/OCR/chunking/retrieval code is tested in CI. The Gemini path is tested only
> against a fake LLM; it has **not** been run against the live API or scored, because that needs your key.

## Install and run

```bash
git clone https://github.com/yogo8347/automated-metadata-generation-system
cd automated-metadata-generation-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install .                                          # core: pymupdf + python-docx only
mars extract sample_docs/sample.pdf                    # JSON on stdout, warnings on stderr
mars extract a.pdf b.docx --out-dir out                # writes out/a.metadata.json ...
```

Optional extras: `pip install ".[ocr]"` (also install the Tesseract program; on Windows the default install folder is found automatically), `".[gemini]"`, `".[ui]"`.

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

**Offline backend on real documents** (62 open-access arXiv papers, Jan-Mar 2023, 8 subject areas; ground truth is
arXiv's own title/author record; no hand labelling; split by paper ID into 26 dev / 36 test; 95% bootstrap CIs).
Heuristics were adjusted while looking at **dev only**. The test split was scored once, blind, then re-scored on the
final code after two generic fixes that came from other documents (the second pass is not blind, hence both rows):

| Metric (test split, n=36) | First blind pass | Shipped code | Baseline |
|---|---|---|---|
| Title exact match | 72.2% [58.3, 86.1] | **69.4% [52.8, 83.3]** | first line of text: 16.7% [5.6, 30.6] |
| Title fuzzy match (similarity >= 0.9) | 80.6% | 77.8% | n/a |
| Title token F1 | 0.912 | 0.884 | first line: 0.534 |
| Author precision / recall / F1 | 0.789 / 0.441 / 0.566 | 0.789 / 0.441 / 0.566 | predict none: F1 0 |

Dev (n=26) for reference: title exact 80.8%, author F1 0.63. Ignoring PDF properties (layout and text only) scored slightly higher on the shipped code (72.2% vs 69.4% title exact, within
noise), so the result does not depend on files carrying good properties.
The earlier synthetic benchmark scored ~98% on titles; **that was misleading**, real papers are about 70% (sample size is small, so the
interval is wide: roughly 53-83%). Recall for authors is low because many papers set authors one per line with
affiliations, as superscripted lists, or in layouts the parser does not understand; when it does return authors they
are right about 79% of the time.

**OCR** (11 pages rasterised from dev papers, OCR'd with Tesseract 5.4, compared with the PDF's own text layer):
word recall 95.1% [92.2, 97.5], word precision 94.2% [91.8, 96.5]. Speed is about 3.5 s per page on a laptop
(a 46-page scan took 160 s). OCR'd text makes title and author guesses less reliable, and the tool warns when that happens.

**Spot checks on 8 private local files** (not part of the scores, since I had to read the true title myself): this surfaced
two real bugs that arXiv papers did not: cover-page titles set low on the page with mixed font sizes, and OCR noise or
URLs being accepted as a title. Both are fixed and have regression tests. Scanned photos/screenshots of web pages
extract text fine but get a wrong title and author (there is no real title block to find).

**Synthetic documents** (`python eval/run_eval.py`, 120 templated docs, seeded) remain as a fast regression test only. It
is saturated (title 98%, keywords 100%), cannot separate good from mediocre, and the keyword truth is circular.

**Summaries and keywords are not scored.** If the document has an "Abstract" heading, the abstract is used as the
summary (found in 22 of 26 dev papers); otherwise a few extractive sentences are used. Keywords are word-frequency
based. Neither has a measured quality figure; a ROUGE-vs-abstract score would be circular for papers.

**Gemini backend: still unmeasured.** It needs your key, so I did not run it. `python eval/gemini_check.py DIR --estimate`
(no network) says a typical arXiv paper needs about 7-8 API calls and about 36k input tokens (rough: characters/4),
so the free tier (15 requests/minute) takes about half a minute per paper. With your own key,
`python eval/gemini_check.py DIR --n 20` scores Gemini against the offline backend on the same dev papers, and `--final`
does the test split. Get the PDFs with `python eval/fetch_arxiv.py DIR` (~180 MB, resumable, backs off when arXiv
rate-limits).

Not checked: embedding-based retrieval (the original used MiniLM; this version uses BM25 so no model download is needed),
non-English documents, DOCX layouts beyond simple ones, handwritten scans.

## Best fit

Reports, articles and papers that have a visible title block and (ideally) an abstract. Weak on: scans of photos,
slides, forms, anything without a title block, and non-English text. For those, expect to review the output; check
`warnings` and `generator.field_sources`.

## Limits

- Authors are found only from a byline-like line near the top or document properties; affiliations, "et al.", or names in
  unusual layouts are missed. Titles on cover pages with logos/dates can be wrong.
- Language detection is English-vs-unknown only.
- Gemini free tier: ~15 requests/minute; batching keeps calls low (~1 per 12k characters), but very large documents may still hit quota and will then fail with a clear error.
- Text sent to Gemini leaves your machine; use `offline` for confidential documents.
- Legacy `.doc`, images, and non-text PDFs without Tesseract are not supported.

## Development

```bash
pip install -e ".[dev,ocr]" && pytest -q && python eval/run_eval.py
```

`metadata_generation.ipynb` is the original notebook, kept for history (see the banner in its first cell).
`skills/mars-metadata/SKILL.md` describes the tool for agent runtimes. Python 3.10+. MIT licensed.
