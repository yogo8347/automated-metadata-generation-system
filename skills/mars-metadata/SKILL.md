---
name: mars-metadata
description: Extract structured metadata (title, authors, keywords, summary, language, word/page counts) from PDF, DOCX or TXT files, locally and offline by default. Use when the user asks to tag, catalogue or summarise documents or generate a metadata record.
---

# MARS metadata

Install once: `pip install mars-metadata` (or `pip install .` from the repo).

Run: `mars extract path/to/file.pdf` → JSON on stdout; warnings on stderr. Several files, or `--out-dir DIR`, are accepted.

- Default backend `offline` runs heuristics on the machine: no network, no API key, no cost.
- `--backend gemini` adds LLM summarisation and `document_type`/`topics`; it needs the **user's own** `GOOGLE_API_KEY` in the environment. Never ask the user to paste a key in chat.
- Scanned PDF pages are OCR'd only if Tesseract is installed; otherwise a warning is printed and those pages are empty.
- `word_count` and `page_count` are computed, not model-generated. `generator.field_sources` says where each field came from.
- Exit code 1 with a one-line `error:` message for missing, empty, encrypted, corrupt or unsupported (`.doc`) files.

Check `warnings` in the output before trusting a record; a title or authors guess from the offline backend can be wrong or empty.
