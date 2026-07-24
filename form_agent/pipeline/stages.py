"""form-agent pipeline stages, subclassing joy-agent's Stage.

Stage responsibilities:
  Agent     - the decision-maker. One vision LLM call per loop step; sees the
              current screenshot + the full running FormState and picks
              exactly one next action (scroll/answer/click_next/
              click_submit/skip/done). Everything about the form is its
              call — there is no separate fast-path/reason routing or
              confidence gating upstream of it.
  Executor  - deterministic click/type/scroll via ToolExecutor. NO LLM.

Geometry resolution (turning "answer this question with value X" into an
actual click/type target) is pure/deterministic and lives in
build_field_decision() below — reused from what used to be the Synthesizer's
job, but it's just option/bbox matching, nothing that needed an LLM.
"""

from __future__ import annotations

import logging

from ..joy import Stage, StageContext
from ..joy.tools.base import ToolExecutor
from .fields import FieldDecision, FieldOption
from .memory import FieldStateMemory
from .state import FormState, Question
from .tools import FORM_TOOLS

logger = logging.getLogger(__name__)

SUBMIT_WORDS = ("submit", "send", "finish", "done")
NEXT_WORDS = ("next", "continue")


def _mem(ctx: StageContext) -> FieldStateMemory:
    return ctx.memory  # type: ignore[return-value]


def _tools(ctx: StageContext) -> ToolExecutor:
    return ToolExecutor(ctx.tool_ctx, FORM_TOOLS)


def _bbox_center(bbox) -> tuple[int, int]:
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return int(sum(xs) / len(xs)), int(sum(ys) / len(ys))


def _bbox_below(bbox, offset_y: int = 40) -> tuple[int, int]:
    xs = [p[0] for p in bbox]
    ys = [p[1] for p in bbox]
    return int(sum(xs) / len(xs)), int(max(ys)) + offset_y


def _find_option(options: list[FieldOption], answer: str) -> FieldOption | None:
    """Exact-match wins over substring so 'Satisfied' doesn't hit 'Unsatisfied'."""
    needle = answer.strip().lower()
    fallback = None
    for opt in options:
        if opt.bbox is None:
            continue
        text = opt.text.strip().lower()
        if text == needle:
            return opt
        if fallback is None and needle in text:
            fallback = opt
    return fallback


# -- Agent (the brain) ----------------------------------------------------


class FormAgentStage(Stage):
    name = "agent"

    def run(self, ctx: StageContext, image, state: FormState, last_outcome: str | None = None) -> dict:
        mem = _mem(ctx)
        services = ctx.tool_ctx.metadata.get("services")
        summary = ctx.context.budget_text("memory", state.summary_for_prompt())
        decision = (
            services.decide_next_action(image, summary, mem.persona, last_outcome)
            if services is not None
            else None
        )
        if not decision or "action" not in decision:
            logger.warning("agent decision call failed or returned malformed JSON — defaulting to scroll")
            return {"action": "scroll", "reasoning": "fallback: no usable decision from the model"}
        return decision


def build_field_decision(question: Question, value: str) -> FieldDecision | None:
    """Resolve an "answer this question with value" decision into a concrete
    click/type target. Returns None when the target isn't currently
    resolvable (question or the specific chosen option isn't on screen right
    now) — the caller treats that as a failed attempt, not a click, so a bad
    LLM choice never produces a mis-click."""
    if question.field_type in ("radio", "checkbox") and question.options:
        selected = [line.strip() for line in value.splitlines() if line.strip()]
        if len(selected) > 1:
            found = [_find_option(question.options, s) for s in selected]
            visible = [o for o in found if o is not None and o.bbox is not None]
            if len(visible) == len(selected):
                points = [_bbox_center(o.bbox) for o in visible]
                return FieldDecision(
                    "click_many", question.question_id, x=points[0][0],
                    y=max(py for _, py in points), text=value, points=points,
                )
            return None
        opt = _find_option(question.options, value)
        if opt is not None and opt.bbox is not None:
            x, y = _bbox_center(opt.bbox)
            return FieldDecision("click", question.question_id, x=x, y=y, text=value)
        return None
    if question.bbox is None:
        return None
    target = None
    for opt in question.options:
        if opt.bbox is not None:
            target = opt.bbox
            break
    if target is not None:
        x, y = _bbox_center(target)
        return FieldDecision(
            "click_and_type", question.question_id, x=x, y=y, text=value, meta={"skip_clear": True},
        )
    x, y = _bbox_below(question.bbox)
    return FieldDecision("click_and_type", question.question_id, x=x, y=y, text=value)


# -- Executor (deterministic, no LLM) ------------------------------------


class FormExecutorStage(Stage):
    name = "executor"

    def run(self, ctx: StageContext, decision: FieldDecision) -> dict:
        tools = _tools(ctx)
        kind = decision.kind
        if kind == "skip":
            return {"executed": "skip"}
        if kind == "click":
            tools.execute("click", {"x": decision.x, "y": decision.y})
        elif kind == "click_many":
            for px, py in decision.points:
                tools.execute("click", {"x": px, "y": py})
        elif kind == "type":
            tools.execute("type_text", {"text": decision.text})
        elif kind == "click_and_type":
            tools.execute("click", {"x": decision.x, "y": decision.y})
            skip = decision.meta.get("skip_clear", False)
            tools.execute("type_text", {"text": decision.text, "skip_clear": skip})
        elif kind == "submit":
            tools.execute("click", {"x": decision.x, "y": decision.y})
        elif kind == "scroll":
            tools.execute("scroll", {})
        elif kind == "scroll_top":
            tools.execute("scroll_to_top", {})
        else:
            raise ValueError(f"Unknown decision kind: {kind!r}")
        return {"executed": kind}


def _is_submit(text: str) -> bool:
    t = text.strip().lower()
    return any(w == t or w in t.split() for w in SUBMIT_WORDS)


def _is_next(text: str) -> bool:
    t = text.strip().lower()
    return any(w == t or w in t.split() for w in NEXT_WORDS)


def _matches_refusal(label: str, refuse_questions) -> bool:
    from .matching import normalize

    nlabel = normalize(label)
    for q in refuse_questions:
        if normalize(q.replace("_", " ")) in nlabel:
            return True
    return False
