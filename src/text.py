"""Unicode-aware tokenisation and longest-first lexicon phrase matching."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import TypeVar

TOKEN_PATTERN = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*", re.UNICODE)
T = TypeVar("T")


def tokenize(text: str) -> list[str]:
    """Casefold words while retaining internal apostrophes and hyphens."""
    return [token.replace("’", "'").casefold() for token in TOKEN_PATTERN.findall(text)]


def match_terms(tokens: list[str], lexicon: Mapping[str, T]) -> Iterator[tuple[int, int, str, T]]:
    """Match unigrams or multi-word terms, preferring the longest at each position."""
    if not tokens or not lexicon:
        return
    max_words = max(term.count(" ") + 1 for term in lexicon)
    start = 0
    while start < len(tokens):
        for size in range(min(max_words, len(tokens) - start), 0, -1):
            term = " ".join(tokens[start:start + size])
            if term in lexicon:
                yield start, start + size, term, lexicon[term]
                start += size
                break
        else:
            start += 1
