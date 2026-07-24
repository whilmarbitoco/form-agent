"""Optional post-run QA cross-check against a completion modal's own
answered/unanswered breakdown (e.g. test_form_random.html's "Form Summary"
modal, which computes real answered/unanswered straight from the live DOM).

This is a testing aid, not a generic pipeline capability — real-world forms
won't expose a modal like this. The core driver never imports or calls
anything here; main.py wires it in explicitly behind --verify-modal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .driver import FieldRecord
from .matching import FUZZY_DEDUP_THRESHOLD, label_similarity

_ANSWERED_HEADER = re.compile(r"^answered$", re.IGNORECASE)
_UNANSWERED_HEADER = re.compile(r"^not\s*answered$", re.IGNORECASE)
_SEPARATOR = re.compile(r"\s+[-–—]\s+")  # hyphen / en dash / em dash


@dataclass
class QADiscrepancy:
    label: str
    agent_status: str
    modal_status: str  # "answered" | "not_answered"


def parse_modal_text(lines: list[str]) -> tuple[list[str], list[str]]:
    """Split OCR'd modal lines into (answered_labels, unanswered_labels)
    using the "Answered" / "Not answered" section headers. Rows in the
    answered section read "label — value"; only the label is kept (the
    value isn't needed to cross-check against the ledger) — if no separator
    survives OCR, the whole line is kept as the label rather than dropped."""
    answered: list[str] = []
    unanswered: list[str] = []
    section: str | None = None
    for raw in lines:
        text = raw.strip()
        if not text:
            continue
        if _ANSWERED_HEADER.match(text):
            section = "answered"
            continue
        if _UNANSWERED_HEADER.match(text):
            section = "unanswered"
            continue
        if section == "answered":
            label = _SEPARATOR.split(text, maxsplit=1)[0].strip()
            if label:
                answered.append(label)
        elif section == "unanswered":
            unanswered.append(text)
    return answered, unanswered


def verify_against_modal(lines: list[str], ledger: list[FieldRecord]) -> list[QADiscrepancy]:
    """Fuzzy-match each ledger label against the modal's own answered/
    not-answered lists (OCR noise means exact string matching would miss
    real matches — reuses the same matcher already proven against OCR jitter
    elsewhere in the pipeline); flag any status disagreement."""
    modal_answered, modal_unanswered = parse_modal_text(lines)
    discrepancies: list[QADiscrepancy] = []
    for record in ledger:
        agent_answered = record.status == "answered"
        modal_says_answered = _best_match(record.label, modal_answered) is not None
        modal_says_unanswered = _best_match(record.label, modal_unanswered) is not None
        if modal_says_answered and not agent_answered:
            discrepancies.append(QADiscrepancy(record.label, record.status, "answered"))
        elif modal_says_unanswered and agent_answered:
            discrepancies.append(QADiscrepancy(record.label, record.status, "not_answered"))
    return discrepancies


def _best_match(label: str, candidates: list[str]) -> str | None:
    for candidate in candidates:
        if label_similarity(label, candidate) >= FUZZY_DEDUP_THRESHOLD:
            return candidate
    return None
