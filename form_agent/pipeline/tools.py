"""Deterministic form-agent tools, registered on an isolated joy-agent registry.

Every screen action is a registered @tool called only by the Executor via
ToolExecutor — never by an LLM as free text. This preserves joy-agent's
security contract: the model can neither invent a tool name nor drive the
mouse. Session/services context is injected through ToolContext.metadata,
outside the LLM's control, which also blocks prompt injection from adversarial
on-screen text.
"""

from __future__ import annotations

from typing import Any

from ..joy import ToolContext
from ..joy.tools.base import ToolRegistry
from .services import FormServices

# Isolated registry so form-agent tools don't collide with joy-agent's global
# default (and so tests can reason about exactly these tools).
FORM_TOOLS = ToolRegistry()


def _services(ctx: ToolContext) -> FormServices:
    services = (ctx.metadata or {}).get("services")
    if services is None:
        raise RuntimeError("No FormServices injected into ToolContext.metadata['services']")
    return services


def _register(name, description, parameters):
    def deco(fn):
        FORM_TOOLS.register(name=name, description=description, parameters=parameters, handler=fn)
        return fn

    return deco


@_register(
    "capture_region",
    "Capture the visible screen region (or a sub-bbox) as an image.",
    {"type": "object", "properties": {"bbox": {"type": "array"}}},
)
def capture_region(ctx: ToolContext, bbox: Any = None):
    return _services(ctx).capture(bbox)


@_register(
    "ocr_extract",
    "Run OCR + field grouping over an image, returning field candidates.",
    {"type": "object", "properties": {"image": {}}},
)
def ocr_extract(ctx: ToolContext, image: Any):
    return _services(ctx).ocr(image)


@_register(
    "click",
    "Move the real mouse to (x, y) and click.",
    {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}}},
)
def click(ctx: ToolContext, x: int, y: int):
    _services(ctx).click(int(x), int(y))
    return {"clicked": [int(x), int(y)]}


@_register(
    "type_text",
    "Type text at the current focus via real keystrokes (clears the field first).",
    {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "skip_clear": {"type": "boolean"},
        },
    },
)
def type_text(ctx: ToolContext, text: str, skip_clear: bool = False):
    svc = _services(ctx)
    if not skip_clear:
        svc.clear_field()
    svc.type_text(text)
    return {"typed": text}


@_register(
    "scroll",
    "Scroll the view down by roughly one viewport.",
    {"type": "object", "properties": {"dy": {"type": "integer"}}},
)
def scroll(ctx: ToolContext, dy: int = 0):
    _services(ctx).scroll()
    return {"scrolled": True}


@_register(
    "scroll_to_top",
    "Jump the view to the top of the form (Ctrl+Home).",
    {"type": "object", "properties": {}},
)
def scroll_to_top(ctx: ToolContext):
    _services(ctx).scroll_to_top()
    return {"scrolled_to_top": True}


@_register(
    "get_field_state",
    "Re-read a field's on-screen state to confirm an action took effect.",
    {
        "type": "object",
        "properties": {
            "field_id": {"type": "string"},
            "bbox": {"type": "array"},
            "expected": {"type": "string"},
        },
    },
)
def get_field_state(ctx: ToolContext, field_id: str, bbox: Any = None, expected: str | None = None):
    return _services(ctx).read_field_state(field_id, bbox=bbox, expected=expected)
