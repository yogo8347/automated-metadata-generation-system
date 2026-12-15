"""LLM backends. The key is only ever read from the environment (GOOGLE_API_KEY)."""
from __future__ import annotations

import os
import time
from typing import Callable, Protocol

from .extract import MarsError

DEFAULT_MODEL = os.environ.get("MARS_MODEL", "gemini-2.5-flash")


class LLM(Protocol):
    name: str

    def generate(self, prompt: str) -> str: ...


class GeminiLLM:
    """Thin wrapper over the `google-genai` SDK with retry/backoff on rate limits.
    NOTE: not exercised against the live API in this repo's tests (needs a user key)."""

    def __init__(self, model: str = DEFAULT_MODEL, retries: int = 4, sleep: Callable[[float], None] = time.sleep):
        key = os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise MarsError("GOOGLE_API_KEY is not set. Export it in your shell (never commit it), or use --backend offline.")
        try:
            from google import genai
        except ImportError:
            raise MarsError("The Gemini backend needs `pip install 'mars-metadata[gemini]'`.")
        self._client = genai.Client(api_key=key)
        self.name = model
        self._retries, self._sleep = retries, sleep

    def generate(self, prompt: str) -> str:
        delay = 2.0
        for attempt in range(self._retries + 1):
            try:
                r = self._client.models.generate_content(model=self.name, contents=prompt)
                return (r.text or "").strip()
            except Exception as e:  # SDK raises different classes per version
                msg = str(e)
                transient = any(c in msg for c in ("429", "500", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
                if not transient or attempt == self._retries:
                    raise MarsError(f"Gemini call failed after {attempt + 1} attempt(s): {msg[:300]}")
                self._sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")
