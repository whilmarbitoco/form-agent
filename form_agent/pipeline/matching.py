"""Fast-path field matching: does an OCR'd label map to a known profile key?

Pure string logic, no LLM — this is what lets simple fields bypass the VLM.
Combines substring containment (the profile key's words appearing in the
label, e.g. "full name" in "what is your full name") with token-overlap and
sequence similarity, so real form labels like "Q1. What is your full name?"
match the profile key "full_name".
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

_QNUM_PREFIX = re.compile(r"^\s*q?\d+[\.\):]?\s*", re.IGNORECASE)
_NON_ALNUM = re.compile(r"[^a-z0-9\s]")


def normalize(text: str) -> str:
    """Lowercase, strip a leading question number, drop punctuation."""
    text = text.lower().strip()
    text = _QNUM_PREFIX.sub("", text)
    text = _NON_ALNUM.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def key_to_phrase(key: str) -> str:
    """Turn a profile key like 'full_name' into 'full name'."""
    return normalize(key.replace("_", " "))


def _token_overlap(a: str, b: str) -> float:
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def match_score(label: str, key: str) -> float:
    """Score how well a profile key matches an OCR'd label, in [0, 1].

    A full substring hit (all the key's words appear contiguously in the
    label) scores 1.0 — that's the common case for real forms. Otherwise
    the score blends token overlap with sequence similarity so near-misses
    still rank sensibly below the fast-path threshold.
    """
    nlabel = normalize(label)
    nkey = key_to_phrase(key)
    if not nlabel or not nkey:
        return 0.0
    if nkey in nlabel:
        return 1.0
    overlap = _token_overlap(nlabel, nkey)
    seq = SequenceMatcher(None, nlabel, nkey).ratio()
    return max(overlap, 0.5 * overlap + 0.5 * seq)


def best_match(label: str, keys) -> tuple[str | None, float]:
    """Return the (key, score) with the highest match for a label."""
    best_key, best = None, 0.0
    for key in keys:
        s = match_score(label, key)
        if s > best:
            best_key, best = key, s
    return best_key, best


def field_id_for(label: str) -> str:
    """Stable per-session id for a field, derived from its normalized label."""
    return normalize(label)


FUZZY_DEDUP_THRESHOLD = 0.85


def label_similarity(a: str, b: str) -> float:
    """Symmetric near-duplicate score between two OCR'd labels, in [0, 1].

    Unlike match_score() (asymmetric key-in-label containment, for matching a
    profile key to a label), this compares two full question labels that may
    differ only by OCR jitter across scans/scrolls — typically a single
    character misread within one word (e.g. "primary" -> "prlmary"), which
    swaps that whole token and tanks token-overlap while barely denting
    character-level similarity. So this takes the *stronger* of the two
    signals rather than blending them: token overlap alone still catches
    word-level noise (word dropped/duplicated), sequence-ratio alone catches
    character-level noise within a word, and same-worded-but-genuinely-
    different questions ("first name?" vs "last name?") score too low on
    both to be mistaken for jitter.
    """
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    overlap = _token_overlap(na, nb)
    seq = SequenceMatcher(None, na, nb).ratio()
    return max(overlap, seq)
