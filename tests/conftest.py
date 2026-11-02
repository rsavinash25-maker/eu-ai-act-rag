"""Shared test setup.

* Makes the project root importable.
* If the real tiktoken encoding can't be downloaded (offline machine), swaps in a tiny
  word-level encoder so the chunking code can still be tested. On CI the real one is used;
  no test depends on exact token counts.
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import tiktoken  # noqa: E402

try:
    tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - only hit when offline
    class _WordEncoding:
        def encode(self, text):
            return text.split(" ")

        def decode(self, tokens):
            return " ".join(tokens)

    tiktoken.get_encoding = lambda name: _WordEncoding()


@pytest.fixture
def chunks():
    """A small fake corpus shaped like the real Chroma records."""
    return [
        {"id": "a::0", "text": "Article 99 Penalties. Fines up to EUR 35 000 000 or 7 % of turnover.",
         "source": "a.md", "title": "Article 99: Penalties", "page_start": 1, "page_end": 1},
        {"id": "b::0", "text": "Article 5 Prohibited AI practices such as social scoring.",
         "source": "b.md", "title": "Article 5: Prohibited AI practices", "page_start": 1, "page_end": 1},
        {"id": "c::0", "text": "Article 3 Definitions. A deployer means a natural or legal person using an AI system.",
         "source": "c.pdf", "title": "", "page_start": 4, "page_end": 5},
    ]
