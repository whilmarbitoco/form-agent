"""Explicit per-question form state for the agentic loop.

Replaces driver.py's old FormMap (survey-only field map) + the field-status
half of FieldStateMemory: one Question per discovered question, carrying its
own identity, current on-screen position, status, value, and attempt
history. This is what lets the agent (see stages.py::FormAgentStage) know
"which Q is what" across scrolls/re-scans without re-deriving it from OCR
text alone every turn.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .fields import FieldCandidate, FieldOption
from .matching import FUZZY_DEDUP_THRESHOLD, label_similarity


@dataclass
class Question:
    question_id: str
    label: str
    field_type: str
    options: list[FieldOption] = field(default_factory=list)
    status: str = "pending"  # pending -> answered | skipped | unreachable
    value: str | None = None
    bbox: list[list[int]] | None = None  # None whenever currently off-screen
    attempts: int = 0
    history: list[str] = field(default_factory=list)
    discovery_order: int = 0


@dataclass
class FormState:
    questions: dict[str, Question] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)
    has_submit: bool = False
    has_next: bool = False
    step: int = 0
    # Ground-truth pixel-diff signal (RealFormServices.at_bottom) — surfaced
    # to the agent every turn so it can reason about being stuck, without
    # Python overriding its choice based on it alone.
    at_bottom: bool = False

    # -- identity resolution (moved from driver.py::FormMap.resolve_id) ---

    def _resolve_id(self, cand: FieldCandidate, min_order: int = 0) -> str | None:
        """Exact id match first, else the closest fuzzy label match above
        FUZZY_DEDUP_THRESHOLD (collapses OCR jitter across scans/scrolls onto
        the question it originally identified). Ties prefer whichever was
        discovered at or after min_order, so answering proceeds top-to-bottom
        without snapping back to an earlier, already-resolved question."""
        if cand.field_id in self.questions:
            return cand.field_id
        qualifying: list[tuple[str, float]] = []
        for qid, q in self.questions.items():
            score = label_similarity(cand.label, q.label)
            if score >= FUZZY_DEDUP_THRESHOLD:
                qualifying.append((qid, score))
        if not qualifying:
            return None
        forward = [(qid, s) for qid, s in qualifying if self.questions[qid].discovery_order >= min_order]
        pool = forward if forward else qualifying
        best_id, _ = max(pool, key=lambda item: item[1])
        return best_id

    # -- merging a fresh OCR scan into the running state -------------------

    def merge_scan(self, candidates: list[FieldCandidate], refuse_questions: list[str] | None = None) -> None:
        from .stages import _matches_refusal  # pure string logic, no LLM

        seen_ids: set[str] = set()
        for cand in candidates:
            qid = self._resolve_id(cand)
            if qid is None:
                qid = cand.field_id
                q = Question(
                    question_id=qid,
                    label=cand.label,
                    field_type=cand.field_type,
                    options=list(cand.options),
                    bbox=cand.bbox,
                    discovery_order=len(self.questions),
                )
                if refuse_questions and _matches_refusal(cand.label, refuse_questions):
                    q.status = "skipped"
                    q.history.append("refused per persona")
                self.questions[qid] = q
                self.order.append(qid)
            else:
                q = self.questions[qid]
                q.bbox = cand.bbox
                q.options = list(cand.options)  # refresh — options can reveal more as a radio scrolls into view
            seen_ids.add(qid)

        for qid, q in self.questions.items():
            if qid not in seen_ids:
                q.bbox = None  # not on screen this scan
        self.step += 1

    # -- what the agent sees every turn ------------------------------------

    def summary_for_prompt(self) -> str:
        lines = [] if self.order else ["(no questions discovered yet)"]
        for qid in self.order:
            q = self.questions[qid]
            visible = "" if q.bbox is not None else " (currently off-screen)"
            if q.status == "answered":
                lines.append(f"[answered] {q.question_id}: {q.label} -> {q.value}{visible}")
            elif q.status == "skipped":
                reason = f" ({q.history[-1]})" if q.history else ""
                lines.append(f"[skipped] {q.question_id}: {q.label}{reason}{visible}")
            elif q.status == "unreachable":
                lines.append(
                    f"[unreachable] {q.question_id}: {q.label} — gave up after {q.attempts} attempt(s){visible}"
                )
            else:
                opts = (
                    f" ({q.field_type}, options: {', '.join(o.text for o in q.options)})"
                    if q.options
                    else f" ({q.field_type})"
                )
                note = f" — last attempt: {q.history[-1]}" if q.history else ""
                lines.append(f"[pending] {q.question_id}: {q.label}{opts}{note}{visible}")
        controls = []
        if self.has_next:
            controls.append("a Next control")
        if self.has_submit:
            controls.append("a Submit control")
        if controls:
            lines.append(f"Page also has {' and '.join(controls)} visible at some point.")
        if self.at_bottom:
            lines.append("Screen has not visibly moved since the last scroll (may be at the bottom).")
        return "\n".join(lines)

    def all_resolved(self) -> bool:
        return bool(self.order) and all(
            self.questions[qid].status != "pending" for qid in self.order
        )


__all__ = ["Question", "FormState"]
