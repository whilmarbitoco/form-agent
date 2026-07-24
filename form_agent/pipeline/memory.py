"""FieldStateMemory: joy-agent MemoryModule for form-filling.

Two jobs beyond the base fetch_context/store interface:
  1. Field-state tracking across scans — which fields are already answered or
     refused, so re-scans after a scroll don't reprocess them (PRD "should
     have"). Keyed by field_id (normalized label), which is stable across
     re-detections of the same question.
  2. A per-session VLM verdict cache keyed on (question_text, option_set), so
     repeated question shapes across a form don't re-invoke the model.

The persona/answer profile is also held here, since the Interpreter pulls it
from Memory (joy-agent's pattern) rather than from the LLM.
"""

from __future__ import annotations

import threading
from typing import Any

from ..joy import MemoryModule


def _verdict_key(question_text: str, option_set) -> str:
    opts = "|".join(sorted(o.lower().strip() for o in (option_set or [])))
    return f"{question_text.lower().strip()}##{opts}"


class FieldStateMemory(MemoryModule):
    def __init__(self, persona: dict[str, Any] | None = None):
        self.persona = persona or {}
        self._answered: dict[str, str] = {}  # field_id -> value/marker
        self._refused: set[str] = set()  # field_id
        self._unreachable: set[str] = set()  # field_id -> forced give-up (not a real answer)
        self._verdict_cache: dict[str, Any] = {}
        # Running notes about this form (mis-grouped-field flags, validator
        # critiques) — cheap to collect (no LLM call to generate them, just
        # recorded from decisions the driver already made) and fed back into
        # the Planner/Synthesizer prompts via fetch_context() so later fields
        # on the same form benefit from what earlier ones revealed.
        self._observations: list[str] = []
        self._lock = threading.Lock()

    # -- MemoryModule interface -----------------------------------------

    def fetch_context(self, query: str = "") -> str:
        with self._lock:
            persona = self.persona.get("persona", "")
            tone = self.persona.get("tone", "")
            answered = len(self._answered)
            refused = len(self._refused)
            observations = list(self._observations)
        parts = []
        if persona:
            parts.append(f"Persona: {persona}")
        if tone:
            parts.append(f"Tone: {tone}")
        parts.append(f"Fields answered so far: {answered}; refused: {refused}")
        if observations:
            parts.append("Form observations so far: " + "; ".join(observations))
        return "\n".join(parts)

    def add_observation(self, note: str) -> None:
        """Record a short note about the form (e.g. a garbled-read flag or a
        validator critique) for later reason-field prompts to see."""
        if not note:
            return
        with self._lock:
            self._observations.append(note)

    def store(self, user_message: str, reply: str) -> None:
        # user_message carries the field_id, reply the value acted on.
        if not user_message:
            return
        with self._lock:
            self._answered[user_message] = reply

    # -- field-state tracking -------------------------------------------

    def is_answered(self, field_id: str) -> bool:
        with self._lock:
            return field_id in self._answered

    def get_answer(self, field_id: str) -> str | None:
        """The raw stored value for an answered field, including the bare
        "clicked" marker used when a decision had no distinct text (see
        _process_field) — unlike answers_so_far(), which deliberately drops
        both for VLM-prompt purposes. None if the field was never answered."""
        with self._lock:
            return self._answered.get(field_id)

    def is_refused(self, field_id: str) -> bool:
        with self._lock:
            return field_id in self._refused

    def is_handled(self, field_id: str) -> bool:
        with self._lock:
            return (
                field_id in self._answered
                or field_id in self._refused
                or field_id in self._unreachable
            )

    def mark_answered(self, field_id: str, value: str = "") -> None:
        with self._lock:
            self._answered[field_id] = value

    def mark_refused(self, field_id: str) -> None:
        with self._lock:
            self._refused.add(field_id)

    def mark_unreachable(self, field_id: str) -> None:
        """Record a forced give-up (stagnation, exhausted retries/defers, an
        unexpected error) — distinct from a genuine answer, so reporting can
        tell the difference instead of both looking like mark_answered(fid, "")."""
        with self._lock:
            self._unreachable.add(field_id)

    def is_unreachable(self, field_id: str) -> bool:
        with self._lock:
            return field_id in self._unreachable

    def unreachable_count(self) -> int:
        with self._lock:
            return len(self._unreachable)

    def answered_count(self) -> int:
        with self._lock:
            return len(self._answered)

    def answers_so_far(self) -> dict[str, str]:
        """field_id -> value for fields answered this run (non-empty, excluding
        the bare 'clicked' marker), so the VLM can stay consistent with earlier
        answers on the same form."""
        with self._lock:
            return {k: v for k, v in self._answered.items() if v and v != "clicked"}

    def refused_count(self) -> int:
        with self._lock:
            return len(self._refused)

    # -- persona lookup --------------------------------------------------

    def fixed_answers(self) -> dict[str, Any]:
        return self.persona.get("fixed_answers", {})

    def refuse_questions(self) -> list[str]:
        return self.persona.get("refuse_questions", [])

    # -- VLM verdict cache ----------------------------------------------

    def get_verdict(self, question_text: str, option_set) -> Any | None:
        with self._lock:
            return self._verdict_cache.get(_verdict_key(question_text, option_set))

    def set_verdict(self, question_text: str, option_set, verdict: Any) -> None:
        with self._lock:
            self._verdict_cache[_verdict_key(question_text, option_set)] = verdict

    def verdict_cache_size(self) -> int:
        with self._lock:
            return len(self._verdict_cache)
