"""Data model for detected form fields and the decisions made about them."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Field type as classified from OCR geometry/content.
FieldType = str  # "text" | "textarea" | "radio" | "checkbox" | "unknown"

# Below this OCR confidence, a field's read is flagged as unreliable (logged
# — see pipeline/services.py).
LOW_CONFIDENCE = 0.6


@dataclass
class FieldOption:
    """One selectable option (radio/checkbox choice) with its click target."""

    text: str
    bbox: list[list[int]] | None = None


@dataclass
class FieldCandidate:
    """A question/field detected on screen.

    field_id is a stable-per-session identifier derived from the normalized
    label, so the same question re-detected after a scroll maps to the same
    id (this is what FormState's identity resolution keys on).
    """

    field_id: str
    label: str
    field_type: FieldType = "unknown"
    bbox: list[list[int]] | None = None
    options: list[FieldOption] = field(default_factory=list)
    ocr_confidence: float = 1.0


@dataclass
class FieldDecision:
    """A concrete action to execute.

    kind is one of: click, click_many, type, click_and_type, submit, scroll,
    scroll_top.
    """

    kind: str
    field_id: str | None = None
    x: int | None = None
    y: int | None = None
    text: str | None = None
    # For click_many (multi-select): one click target per selected option.
    points: list[tuple[int, int]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)
