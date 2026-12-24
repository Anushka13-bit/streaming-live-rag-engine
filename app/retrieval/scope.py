"""Limits a search to the documents a question names.

Documents sharing an id prefix (VENUE_001, VENUE_002) are alternatives to each
other, so naming one rules out the rest. Other prefixes (POLICY_001) are shared
rules and always stay searchable.
"""

from __future__ import annotations

import re

from app.controller.intent_stability import STOPWORDS

_WORD_RE = re.compile(r"[A-Za-z0-9]+")


def title_words(title: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(title)]


def named_docs(text: str, titles: dict[str, str]) -> set[str]:
    """Doc ids whose title is mentioned in `text`.

    shortcut: matches a title's first two words in any case, or its first word
    if capitalized ("Ironworks"). Add an alias list if people use other names.
    """
    words = _WORD_RE.findall(text)
    lowered = f" {' '.join(words).lower()} "
    named = set()
    for doc_id, title in titles.items():
        parts = title_words(title)
        if not parts:
            continue
        first_word_named = parts[0] not in STOPWORDS and parts[0].capitalize() in words
        if first_word_named or (len(parts) > 1 and f" {parts[0]} {parts[1]} " in lowered):
            named.add(doc_id)
    return named


def allowed_docs(named: set[str], titles: dict[str, str]) -> set[str] | None:
    """Doc ids to search, or None for no limit."""
    if not named:
        return None
    groups = {d.rsplit("_", 1)[0] for d in named}
    return {d for d in titles if d in named or d.rsplit("_", 1)[0] not in groups}
