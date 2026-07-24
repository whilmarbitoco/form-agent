"""FormFillingPipeline: a single LLM-centered agentic loop.

Every step: capture + OCR the visible region, merge freshly-read questions
into the running FormState, then ask the agent (one vision LLM call — see
stages.py::FormAgentStage) to pick exactly ONE next action:

    scroll | answer | skip | click_next | click_submit | done

Python only executes whatever the agent picks. There is no separate
survey/fill/verify phase, no fast-path/reason routing, and no confidence
gating — the agent owns every question individually, with the full running
state handed to it each turn so it always knows what's been asked, answered,
or attempted-and-failed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

from ..joy import BudgetContextManager, StageContext, ToolContext
from .fields import FieldDecision, FieldOption
from .memory import FieldStateMemory
from .services import FormServices, RealFormServices
from .stages import FormAgentStage, FormExecutorStage, _bbox_center, _is_next, _is_submit, build_field_decision
from .state import FormState

logger = logging.getLogger(__name__)

KILL_SWITCH_HOTKEY = "<ctrl>+<alt>+q"


@dataclass
class FieldRecord:
    """One question's final state — the QA-legible unit RunReport.field_ledger
    is built from, so a run's accuracy can be audited without reading logs."""

    field_id: str
    label: str
    status: str  # "answered" | "skipped" | "unreachable" | "pending"
    value: str | None = None


@dataclass
class RunReport:
    steps: int = 0
    answered: int = 0
    skipped: int = 0
    unreachable: int = 0
    scrolls: int = 0
    submitted: bool = False
    errors: int = 0
    stopped_reason: str = ""
    field_ledger: list[FieldRecord] = field(default_factory=list)


@dataclass
class FormFillingPipeline:
    services: FormServices
    memory: FieldStateMemory
    reasoning_enabled: bool = True
    allow_submit: bool = False
    max_steps: int | None = None  # retained for API compat; superseded by max_total_steps below
    max_total_steps: int = 200  # overall runaway-cost guard, across every page
    max_field_attempts: int = 3  # hard cap on retries for the SAME question

    agent: FormAgentStage = field(default_factory=FormAgentStage)
    executor: FormExecutorStage = field(default_factory=FormExecutorStage)

    def __post_init__(self):
        self._stop = False
        self._hotkey_listener = None
        self._stop_check: Callable[[], bool] = lambda: False
        if self.max_steps is not None:
            self.max_total_steps = self.max_steps

    # -- construction ----------------------------------------------------

    @classmethod
    def from_config(cls, config, persona: dict | None = None, allow_submit: bool = False, **kw):
        """Build a production pipeline over real capture/OCR/VLM/controller."""
        memory = FieldStateMemory(persona=persona or {})
        services = RealFormServices(config, persona=persona or {})
        return cls(
            services=services,
            memory=memory,
            reasoning_enabled=bool(config.vlm_endpoint),
            allow_submit=allow_submit,
            max_total_steps=getattr(config, "max_total_steps", 200),
            max_field_attempts=getattr(config, "max_field_attempts", 3),
            **kw,
        )

    # -- stop control ----------------------------------------------------

    def request_stop(self) -> None:
        self._stop = True

    def _stopped(self) -> bool:
        return self._stop or self._stop_check()

    def _make_ctx(self) -> StageContext:
        tool_ctx = ToolContext(metadata={"services": self.services})
        ctx = StageContext(memory=self.memory, tool_ctx=tool_ctx, context=BudgetContextManager())
        ctx.state["has_vlm"] = self.reasoning_enabled
        return ctx

    # -- the loop ----------------------------------------------------------

    def run(self, stop_check: Callable[[], bool] | None = None) -> RunReport:
        ctx = self._make_ctx()
        report = RunReport()
        self._stop_check = stop_check or (lambda: False)

        # Establish focus on the target window once, explicitly, before the
        # first (possibly keyboard-only) action — see claim_focus() docstring.
        self.services.claim_focus()

        state = FormState()
        last_outcome: str | None = None

        for _ in range(self.max_total_steps):
            if self._stopped():
                report.stopped_reason = "stopped"
                break

            image = self.services.capture()
            candidates = self.services.ocr(image)
            report.steps += 1

            question_cands = []
            submit_opt: FieldOption | None = None
            next_opt: FieldOption | None = None
            for cand in candidates:
                if _is_submit(cand.label):
                    submit_opt = FieldOption(text=cand.label, bbox=cand.bbox)
                    continue
                if _is_next(cand.label):
                    next_opt = FieldOption(text=cand.label, bbox=cand.bbox)
                    continue
                for opt in cand.options:
                    if _is_submit(opt.text):
                        submit_opt = opt
                    elif _is_next(opt.text):
                        next_opt = opt
                question_cands.append(cand)

            state.merge_scan(question_cands, refuse_questions=self.memory.refuse_questions())
            state.has_submit = state.has_submit or submit_opt is not None
            state.has_next = state.has_next or next_opt is not None
            state.at_bottom = bool(self.services.at_bottom())

            decision = self.agent.run(ctx, image, state, last_outcome)
            action = decision.get("action")
            last_outcome = None

            try:
                if action == "scroll":
                    self.executor.run(ctx, FieldDecision(kind="scroll"))
                    report.scrolls += 1

                elif action == "answer":
                    last_outcome = self._answer_question(ctx, state, decision, report)

                elif action == "skip":
                    last_outcome = self._skip_question(state, decision)

                elif action in ("click_next", "click_submit"):
                    if action == "click_submit" and not self.allow_submit:
                        logger.info(
                            "Agent requested submit, but --allow-submit is off — stopping without submitting."
                        )
                        report.stopped_reason = "form_complete"
                        break
                    control = next_opt if action == "click_next" else submit_opt
                    if control is None or control.bbox is None:
                        last_outcome = (
                            f"{action.replace('_', ' ').title()} control isn't currently visible "
                            "— scroll to find it first."
                        )
                    else:
                        x, y = _bbox_center(control.bbox)
                        self.executor.run(ctx, FieldDecision(kind="submit", x=x, y=y))
                        logger.info("Clicked %s at (%s, %s)", action, x, y)
                        if action == "click_submit":
                            report.submitted = True
                            report.stopped_reason = "submitted"
                            break
                        state = FormState()  # new page — start discovery over
                        last_outcome = "Clicked Next; this is a new page, re-discover its questions."

                elif action == "done":
                    incomplete = sum(1 for q in state.questions.values() if q.status == "pending")
                    if incomplete:
                        logger.warning("agent declared done with %d question(s) still pending", incomplete)
                        report.stopped_reason = "done_incomplete"
                    else:
                        report.stopped_reason = "done_all_resolved"
                    break

                else:
                    logger.warning("agent returned an unrecognized action %r — treating as scroll", action)
                    self.executor.run(ctx, FieldDecision(kind="scroll"))
                    report.scrolls += 1
            except Exception:
                logger.error("unexpected error handling action %r (possible bug)", action, exc_info=True)
                report.errors += 1
                last_outcome = "An unexpected internal error occurred handling the last action."

        if not report.stopped_reason:
            report.stopped_reason = "max_steps_reached"

        report.answered = sum(1 for q in state.questions.values() if q.status == "answered")
        report.skipped = sum(1 for q in state.questions.values() if q.status == "skipped")
        report.unreachable = sum(1 for q in state.questions.values() if q.status == "unreachable")
        report.field_ledger = self._build_field_ledger(state)
        return report

    # -- action handlers ---------------------------------------------------

    def _answer_question(self, ctx: StageContext, state: FormState, decision: dict, report: RunReport) -> str:
        qid = decision.get("question_id")
        value = decision.get("value")
        q = state.questions.get(qid)
        if q is None:
            return f"Unknown question_id {qid!r} — no such question in the current form state."
        if q.status != "pending":
            return f"{qid!r} is already {q.status} — no action taken. Pick a different question or action."
        if not value:
            return f"No value provided for {qid!r} — nothing to answer with."

        field_decision = build_field_decision(q, value)
        if field_decision is not None and self._target_below_fold(field_decision):
            field_decision = None
        if field_decision is None:
            return self._record_failed_attempt(q, "target not currently resolvable on screen")

        self.executor.run(ctx, field_decision)
        state_check = self.services.read_field_state(qid, bbox=q.bbox, expected=value)
        present = state_check.get("present", True)
        matches = state_check.get("matches_expected")

        if present and matches is not False:
            q.status = "answered"
            q.value = value
            q.attempts = 0
            logger.info("answered %s: %s -> %s", qid, q.label, value)
            return f"Answered {qid!r} with {value!r} — confirmed."

        read_text = state_check.get("read_text", "")
        note = (
            f"expected {value!r} but re-read shows {read_text!r}"
            if present
            else "field no longer present after the action"
        )
        return self._record_failed_attempt(q, note)

    def _record_failed_attempt(self, q, note: str) -> str:
        q.attempts += 1
        q.history.append(note)
        if q.attempts >= self.max_field_attempts:
            q.status = "unreachable"
            logger.info("giving up on '%s' after %d attempt(s): %s", q.label, q.attempts, note)
            return f"Gave up on {q.question_id!r} after {q.attempts} attempt(s): {note}."
        logger.info("attempt %d/%d on '%s' didn't stick: %s", q.attempts, self.max_field_attempts, q.label, note)
        return f"Attempt on {q.question_id!r} failed: {note}. You can try again with a different value or approach."

    def _skip_question(self, state: FormState, decision: dict) -> str:
        qid = decision.get("question_id")
        q = state.questions.get(qid)
        if q is None:
            return f"Unknown question_id {qid!r} — no such question in the current form state."
        if q.status != "pending":
            return f"{qid!r} is already {q.status} — skip ignored."
        q.status = "skipped"
        q.history.append(decision.get("reasoning") or "agent chose to skip")
        return f"Skipped {qid!r}."

    def _target_below_fold(self, decision: FieldDecision) -> bool:
        if decision.y is None:
            return False
        bottom = self.services.region_bottom()
        return bottom is not None and decision.y > bottom

    def _build_field_ledger(self, state: FormState) -> list[FieldRecord]:
        return [
            FieldRecord(qid, state.questions[qid].label, state.questions[qid].status, value=state.questions[qid].value)
            for qid in state.order
        ]

    # -- optional kill switch (keeps the graceful-stop hotkey working) ---

    def start_kill_switch(self):
        try:
            from pynput import keyboard
        except ImportError:
            logger.warning("pynput not installed; %s hotkey unavailable.", KILL_SWITCH_HOTKEY)
            return None
        listener = keyboard.GlobalHotKeys({KILL_SWITCH_HOTKEY: self.request_stop})
        listener.start()
        self._hotkey_listener = listener
        return listener


# Re-export so `from form_agent.pipeline import FormServices` works.
__all__ = ["FormFillingPipeline", "RunReport", "FormServices"]
