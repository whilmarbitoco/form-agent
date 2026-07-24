"""FormServices: the I/O boundary the deterministic tools delegate to.

This is the real-vs-mock swap point. The `@tool` handlers in tools.py are thin
and side-effect-only; all actual screen capture, OCR, and OS input goes through
a FormServices implementation injected via ToolContext.metadata["services"].

  - RealFormServices wraps form-agent's existing ScreenCapture / OCRReader /
    GUIController building blocks (imported lazily so offline tests never pull
    in httpx/pyautogui).
  - Tests supply a scripted stand-in with the same surface.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any, Protocol, runtime_checkable

from .fields import LOW_CONFIDENCE, FieldCandidate, FieldOption
from .matching import field_id_for, normalize

logger = logging.getLogger(__name__)

# Strips a reasoning model's <think>/<thinking> preamble before JSON
# extraction — see decide_next_action().
_THINK_BLOCK = re.compile(r"<think(?:ing)?>.*?</think(?:ing)?>", re.IGNORECASE | re.DOTALL)


@runtime_checkable
class FormServices(Protocol):
    def claim_focus(self) -> None: ...
    def capture(self, bbox: tuple[int, int, int, int] | None = None) -> Any: ...
    def ocr(self, image: Any) -> list[FieldCandidate]: ...
    def raw_text_lines(self, image: Any) -> list[str]: ...
    def click(self, x: int, y: int) -> None: ...
    def type_text(self, text: str) -> None: ...
    def clear_field(self) -> None: ...
    def scroll(self) -> None: ...
    def scroll_to_top(self) -> None: ...
    def read_field_state(
        self,
        field_id: str,
        bbox: list[list[int]] | None = None,
        expected: str | None = None,
    ) -> dict[str, Any]: ...
    def decide_next_action(
        self,
        image: Any,
        state_summary: str,
        persona: dict[str, Any],
        last_outcome: str | None = None,
    ) -> dict[str, Any] | None: ...
    def at_bottom(self) -> bool: ...
    def region_bottom(self) -> int | None: ...


class RealFormServices:
    """Production adapter over form-agent's capture/ocr/controller/vlm.

    Heavy dependencies (httpx for OCR, pyautogui via GUIController) are
    imported lazily in __init__ so importing this module stays cheap and
    offline-test-safe.
    """

    def __init__(self, config, persona: dict | None = None):
        from ..actuation.controller import GUIController
        from ..perception.capture import ScreenCapture
        from ..perception.ocr import create_ocr

        self.config = config
        self.persona = persona or {}
        self._capture = ScreenCapture(
            region=config.screenshot_region,
            window_title=getattr(config, "capture_window_title", None),
            window_crop_top=getattr(config, "capture_window_crop_top", 0),
        )
        self._controller = GUIController(
            min_delay=config.action_delay_seconds,
            max_delay=config.action_delay_seconds * 3,
            mouse_duration=config.human_move_duration,
        )
        self._ocr = create_ocr(config)

        self._vlm = None
        if config.vlm_endpoint:
            from ..perception.vision import VLMClient

            self._vlm = VLMClient(
                base_url=config.vlm_endpoint,
                model=config.vlm_model,
                api_key=config.vlm_api_key,
                timeout=config.vlm_timeout,
                max_retries=config.vlm_max_retries,
            )
        self._last_field_ids: set[str] = set()
        self._prev_field_ids: set[str] = set()
        self._last_image = None
        self._prev_image = None

        # Circuit breaker: after N consecutive VLM failures in this run, stop
        # paying the full timeout x (retries+1) cost per call and fail fast.
        self._vlm_consecutive_failures = 0
        self._vlm_circuit_open = False
        self._vlm_circuit_threshold = getattr(config, "vlm_circuit_breaker_threshold", 3)

    def _region_offset(self) -> tuple[int, int]:
        # Delegates to the capture's own last-resolved area rather than the
        # static config: window-title capture re-locates the window (and can
        # crop its top) on every grab, so a fixed screenshot_region-derived
        # offset would be stale/wrong for anything but static-region capture.
        return self._capture.last_offset()

    def capture(self, bbox=None):
        if bbox is not None:
            # Scoped grab (e.g. Validator re-checking one field) — never
            # touches _last_image/_prev_image, which at_bottom()'s pixel diff
            # depends on staying full-region-scan-to-scan.
            return self._grab_bbox(bbox)
        image = self._capture.grab()
        self._prev_image = self._last_image
        self._last_image = image
        return image

    def _grab_bbox(self, bbox, pad: int = 0):
        """Grab just the given absolute-screen bbox (plus padding), bypassing
        the configured capture region entirely — used for a fast, targeted
        re-read instead of a full-region re-capture."""
        from PIL import Image

        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
        area = {
            "left": x0 - pad,
            "top": y0 - pad,
            "width": (x1 - x0) + 2 * pad,
            "height": (y1 - y0) + 2 * pad,
        }
        shot = self._capture.sct.grab(area)
        return Image.frombytes("RGB", shot.size, shot.rgb)

    def ocr(self, image) -> list[FieldCandidate]:
        if self._ocr is None:
            return []
        lines = self._ocr.read(image)
        logger.debug("OCR returned %d raw line(s)", len(lines))
        for ln in lines[:8]:
            logger.debug("  OCR line: %r", ln.get("text", "")[:100])
        # OCR bboxes are relative to the captured region; shift them to
        # absolute screen coordinates so downstream clicks land correctly.
        left, top = self._region_offset()
        if left or top:
            for line in lines:
                bb = line.get("bbox")
                if bb:
                    line["bbox"] = [[int(p[0]) + left, int(p[1]) + top] for p in bb]
        fields = _group_lines_into_fields(lines)
        type_counts = Counter(f.field_type for f in fields)
        logger.info(
            "OCR scan: %d line(s) -> %d field(s) (%s)",
            len(lines),
            len(fields),
            ", ".join(f"{n} {t}" for t, n in type_counts.most_common()) or "none",
        )
        for f in fields:
            logger.debug(
                "  field [%s] %r  bbox=%s  opts=%d",
                f.field_type, f.label[:60], f.bbox is not None, len(f.options),
            )
            if f.ocr_confidence < LOW_CONFIDENCE:
                logger.info(
                    "  low-confidence read (%.2f): [%s] %r",
                    f.ocr_confidence, f.field_type, f.label[:60],
                )
        self._prev_field_ids = self._last_field_ids
        self._last_field_ids = {f.field_id for f in fields}
        return fields

    def raw_text_lines(self, image) -> list[str]:
        """Plain OCR'd strings, skipping _group_lines_into_fields entirely —
        that grouping is tuned for form-field heuristics (question-start
        regex, noise filtering) that would mangle something that isn't a
        form, like a completion modal's bullet list. Testing/QA use only
        (see pipeline/qa.py) — the core pipeline never calls this."""
        if self._ocr is None:
            return []
        lines = self._ocr.read(image)
        return [ln.get("text", "").strip() for ln in lines if ln.get("text", "").strip()]

    def _ensure_target_foreground(self) -> None:
        # No-op for static-region/monitor capture (today's behavior,
        # unchanged). For window-title capture, re-confirm and re-raise the
        # target window immediately before acting — not just before the last
        # screenshot — so a window that lost focus between scan and action
        # (another app raised, alt-tab) doesn't silently receive the click or
        # keystroke instead.
        title = getattr(self.config, "capture_window_title", None)
        if not title:
            return
        from ..perception.capture import ensure_foreground

        ensure_foreground(title)

    def claim_focus(self) -> None:
        """Establish focus on the target window once, explicitly, before the
        run does anything — survey's first actions are scroll_to_top/scroll,
        which are keyboard-only and have no click to fall back on for
        transferring OS focus. Without this, the last thing the user
        interacted with before clicking Start (e.g. the Tk toolbar) keeps
        keyboard focus, and every scroll keystroke goes nowhere — silently,
        since Windows' foreground-lock blocks SetForegroundWindow without
        raising. No-op for static-region capture (nothing to foreground)."""
        self._ensure_target_foreground()

    def click(self, x: int, y: int) -> None:
        self._ensure_target_foreground()
        self._controller.human_delay()
        self._controller.move(x, y)
        self._controller.click()

    def type_text(self, text: str) -> None:
        self._ensure_target_foreground()
        self._controller.human_delay()
        self._controller.type_text(text)

    def clear_field(self) -> None:
        self._ensure_target_foreground()
        self._controller.clear_field()

    def scroll(self) -> None:
        self._ensure_target_foreground()
        self._controller.human_delay()
        self._controller.scroll()

    def scroll_to_top(self) -> None:
        self._ensure_target_foreground()
        self._controller.human_delay()
        self._controller.scroll_to_top()

    def read_field_state(self, field_id: str, bbox=None, expected: str | None = None) -> dict:
        # No bbox to re-check (fast_path/non-reason actions never pass one,
        # see FormValidatorStage) — stay lenient, same as before this field
        # was wired up. A bbox re-read is scoped to just that field's small
        # region via _grab_bbox, not a full-region re-capture, so it costs a
        # fraction of a normal scan and never mutates at_bottom()'s tracking.
        if bbox is None or self._ocr is None:
            return {"present": True}
        image = self._grab_bbox(bbox, pad=12)
        lines = self._ocr.read(image)
        read_text = " ".join(ln.get("text", "").strip() for ln in lines if ln.get("text", "").strip())
        present = bool(read_text)
        matches: bool | None = None
        if expected:
            norm_expected, norm_read = normalize(expected), normalize(read_text)
            matches = bool(norm_expected) and (norm_expected in norm_read or norm_read in norm_expected)
        return {"present": present, "read_text": read_text, "matches_expected": matches}

    def decide_next_action(
        self,
        image,
        state_summary: str,
        persona: dict,
        last_outcome: str | None = None,
    ) -> dict | None:
        """The one LLM call per loop step: given the current screenshot and
        the full running form state, the model picks exactly one next action
        (see stages.py::FormAgentStage / config.py's DEFAULT_VLM_SYSTEM_PROMPT
        for the JSON action schema). Returns None on any failure (network,
        malformed JSON) — the caller degrades to a safe default action."""
        if self._vlm is None:
            return None
        if self._vlm_circuit_open:
            logger.debug("VLM circuit open — skipping call without contacting the model")
            return None
        import openai

        from ..joy.llm.base import extract_json

        system = self.config.vlm_system_prompt.replace(
            "{persona_profile}", _render_persona_profile(persona)
        )
        user = _build_agent_user_prompt(state_summary, last_outcome)
        try:
            raw = self._vlm.describe(image, user, system=system)
        except openai.APIError as exc:
            self._record_vlm_failure(exc, unexpected=False)
            return None
        except Exception:
            self._record_vlm_failure(None, unexpected=True)
            return None
        self._vlm_consecutive_failures = 0
        # Reasoning models (e.g. Groq's qwen3.6-27b) prepend a <think>...</think>
        # block before the actual JSON. Left in, its prose can itself contain
        # stray '{'/'}' characters that corrupt extract_json's naive
        # first-brace-to-last-brace scan — strip it first.
        cleaned = _THINK_BLOCK.sub("", raw or "").strip()
        try:
            return extract_json(cleaned or raw or "")
        except ValueError:
            logger.warning("agent decision response was not valid JSON: %r", (cleaned or raw or "")[:200])
            return None

    def _record_vlm_failure(self, exc: Exception | None, unexpected: bool) -> None:
        self._vlm_consecutive_failures += 1
        if unexpected:
            logger.error("VLM call failed with unexpected error (possible bug)", exc_info=True)
        else:
            logger.warning(
                "VLM call failed (transient): %s: %s",
                type(exc).__name__ if exc is not None else "?",
                exc,
            )
        if self._vlm_consecutive_failures >= self._vlm_circuit_threshold and not self._vlm_circuit_open:
            self._vlm_circuit_open = True
            logger.warning(
                "VLM circuit breaker OPEN after %d consecutive failures — remaining "
                "steps will default to a safe action without contacting the VLM",
                self._vlm_consecutive_failures,
            )

    def vlm_circuit_open(self) -> bool:
        return self._vlm_circuit_open

    def at_bottom(self) -> bool:
        # Ground truth: did the last scroll actually move anything on screen?
        # A raw pixel diff is independent of OCR/grouping, so it still
        # correctly reports "not at bottom" when a field-parsing miss (not a
        # real end-of-page) is why no new fields showed up on the last scan.
        if self._prev_image is not None and self._last_image is not None:
            return _images_equal(self._prev_image, self._last_image)
        # Before two frames exist, fall back to the field-id heuristic.
        return bool(self._last_field_ids) and self._last_field_ids <= self._prev_field_ids

    def region_bottom(self) -> int | None:
        # Absolute screen y of the bottom edge of the captured region, so the
        # driver can defer any click target that would land below the fold.
        # See _region_offset() — dynamic for window-title capture.
        return self._capture.last_bottom()


def _images_equal(a: Any, b: Any) -> bool:
    """Pixel-identical, not just same-size — a scrolled page almost always
    shifts at least one pixel, so this stays a strict (safe-by-default)
    check: any doubt reports "not equal" i.e. "not at bottom yet"."""
    from PIL import Image, ImageChops

    if not isinstance(a, Image.Image) or not isinstance(b, Image.Image):
        return False
    if a.size != b.size:
        return False
    return ImageChops.difference(a, b).getbbox() is None


def _render_persona_profile(persona: dict) -> str:
    """One-line profile fed into the system prompt's {persona_profile} slot: who
    the persona is, their tone, and any predefined fixed_answers (so the model
    can use them verbatim without re-deriving them)."""
    parts: list[str] = []
    who = persona.get("persona")
    tone = persona.get("tone")
    if who:
        parts.append(str(who))
    if tone:
        parts.append(f"tone: {tone}")
    fixed = persona.get("fixed_answers") or {}
    if fixed:
        rendered = "; ".join(f"{str(k).replace('_', ' ')}={v}" for k, v in fixed.items())
        parts.append(f"known answers: {rendered}")
    return " | ".join(parts) if parts else "(no persona details provided)"


def _build_agent_user_prompt(state_summary: str, last_outcome: str | None) -> str:
    """The user turn: the full running form state (see FormState.summary_for_prompt),
    plus the outcome of the previous action if there was one — surfaced first so a
    rejected/failed attempt isn't blindly repeated."""
    lines: list[str] = []
    if last_outcome:
        lines.append(f"Outcome of your last action: {last_outcome}")
        lines.append("")
    lines.append("CURRENT FORM STATE:")
    lines.append(state_summary)
    lines.append("")
    lines.append("Decide the next action.")
    return "\n".join(lines)


def _group_lines_into_fields(lines: list[dict]) -> list[FieldCandidate]:
    """Heuristic grouping of raw OCR lines into question fields.

    A line ending in "?" (or looking like a "Qn." prompt) starts a new field;
    subsequent short lines before the next question become its options. Text
    fields have no options. This is deliberately simple — real layout
    understanding is the VLM's job on the reason path.

    Lines that look like non-form noise (log/code/path fragments picked up
    from an overlapping window) are dropped before they can become a phantom
    field or corrupt a real field's option list — see _looks_like_noise().
    """
    fields: list[FieldCandidate] = []
    current: FieldCandidate | None = None
    for line in lines:
        text = line["text"].strip()
        if not text or _looks_like_noise(text):
            continue
        confidence = float(line.get("confidence", 1.0))
        is_question = text.endswith("?") or bool(_looks_like_prompt(text))
        if is_question:
            current = FieldCandidate(
                field_id=field_id_for(text),
                label=text,
                field_type="text",
                bbox=line.get("bbox"),
                ocr_confidence=confidence,
            )
            fields.append(current)
        elif current is not None:
            current.options.append(FieldOption(text=text, bbox=line.get("bbox")))
            current.ocr_confidence = min(current.ocr_confidence, confidence)
    for f in fields:
        # A text/textarea input's own placeholder is never a real option — if
        # it's the field's first "option", nothing that follows can turn this
        # into a genuine radio/checkbox list either. Without this, any single
        # stray line after the placeholder (scroll-boundary bleed from an
        # adjacent card, OCR noise) flips a plain text field into a "radio"
        # with unmatchable pseudo-options — it can never resolve, burns every
        # defer attempt, and ends up wrongly marked unreachable.
        if f.options and _PLACEHOLDER_PATTERN.match(f.options[0].text.strip()):
            continue
        if len(f.options) >= 2:
            f.field_type = "radio"
    return fields


def _looks_like_prompt(text: str) -> bool:
    return bool(re.match(r"^\s*q?\d+[\.\):]", text, re.IGNORECASE))


# The placeholder rendered inside a plain text/textarea input (both test
# forms use this exact phrase) — never a real selectable option.
_PLACEHOLDER_PATTERN = re.compile(r"^type\s+your\s+answer$", re.IGNORECASE)


# Patterns that indicate a line is code/log/UI-chrome noise, not real form
# content — e.g. text OCR picked up from a terminal or file explorer window
# overlapping the capture region. Deliberately narrow: must not reject short
# legitimate options like "Yes", "No", "N/A", "Go", "$100", "5".
_NOISE_PATTERNS = [
    re.compile(r"\b\d{1,2}:\d{2}:\d{2}\b"),  # HH:MM:SS timestamp
    re.compile(r"^[A-Za-z]:\\"),  # Windows path
    re.compile(r"/[\w.\-]+/[\w.\-]+"),  # unix-ish path (2+ segments)
    re.compile(r"^(INFO|DEBUG|WARNING|ERROR|TRACE|CRITICAL)[:\s]", re.IGNORECASE),
    re.compile(r"^(Traceback|File \"|\s+at\s)"),
    re.compile(r"^[$#>]\s"),  # shell prompt
    re.compile(r"0x[0-9a-fA-F]{4,}"),  # hex address/id
    re.compile(r"^[A-Za-z0-9_./\\-]{2,}\.(py|js|ts|log|txt|json|exe)\b"),  # filename.ext
]


def _looks_like_noise(text: str) -> bool:
    if any(p.search(text) for p in _NOISE_PATTERNS):
        return True
    # High symbol/digit density with no spaces and length > ~6 reads as code,
    # not a form label/option ("N/A", "$100", "5" stay short enough to pass).
    if len(text) > 6 and " " not in text:
        alnum_ratio = sum(c.isalnum() for c in text) / len(text)
        symbol_ratio = sum(not c.isalnum() and not c.isspace() for c in text) / len(text)
        if symbol_ratio > 0.3 or alnum_ratio < 0.5:
            return True
    return False
