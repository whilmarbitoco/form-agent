"""Scripted FormServices for offline pipeline tests.

Simulates a scrollable, multi-screen form. `scroll()` advances the visible
screen; `ocr()` returns the fields for the current screen. `decide_next_action`
plays back a scripted sequence of agent decisions (one per call) — tests
express a whole run as an ordered action script instead of scripting
per-field answers, mirroring what the real agentic loop actually does: one
decision per step, not a batch of per-field answers.
"""

from __future__ import annotations

from form_agent.pipeline.fields import FieldCandidate, FieldOption


def bbox(y0, y1, x0=10, x1=200):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


class MockFormServices:
    def __init__(self, screens: list[list[FieldCandidate]], actions: list[dict] | None = None,
                 field_states: dict | None = None):
        self.screens = screens
        self.pos = 0
        # Ordered agent decisions, consumed one per decide_next_action() call.
        # Once exhausted, defaults to {"action": "done"} so a run can't spin
        # forever just because a test under-scripted it.
        self.actions = list(actions or [])
        self._action_calls = 0
        # question_id -> a single {"present", "read_text", "matches_expected"}
        # dict, or a list of them consumed in order (repeating the last entry
        # once exhausted — same scripting convention as `actions`) for
        # retry tests: e.g. [{"matches_expected": False}, {"matches_expected": True}].
        self.field_states = field_states or {}
        self._field_state_counts: dict[str, int] = {}
        # recorded activity
        self.clicks: list[tuple[int, int]] = []
        self.typed: list[str] = []
        self.cleared = 0
        self.scrolls = 0
        self.ocr_calls = 0
        self.focus_claims = 0
        # (state_summary, last_outcome) for every decide_next_action() call.
        self.decide_calls: list[tuple[str, str | None]] = []

    def claim_focus(self):
        self.focus_claims += 1

    def capture(self, bbox=None):
        return f"screen:{self.pos}"

    def ocr(self, image):
        self.ocr_calls += 1
        return list(self.screens[self.pos]) if self.pos < len(self.screens) else []

    def click(self, x, y):
        self.clicks.append((x, y))

    def type_text(self, text):
        self.typed.append(text)

    def clear_field(self):
        self.cleared += 1

    def scroll(self):
        self.scrolls += 1
        if self.pos < len(self.screens) - 1:
            self.pos += 1

    def scroll_to_top(self):
        self.pos = 0

    def read_field_state(self, field_id, bbox=None, expected=None):
        if field_id not in self.field_states:
            return {"present": True, "read_text": expected, "matches_expected": True}
        value = self.field_states[field_id]
        if isinstance(value, list):
            i = self._field_state_counts.get(field_id, 0)
            self._field_state_counts[field_id] = i + 1
            return value[min(i, len(value) - 1)]
        return value

    def decide_next_action(self, image, state_summary, persona, last_outcome=None):
        self.decide_calls.append((state_summary, last_outcome))
        if self._action_calls >= len(self.actions):
            return {"action": "done"}
        action = self.actions[self._action_calls]
        self._action_calls += 1
        return action

    def at_bottom(self):
        return self.pos >= len(self.screens) - 1

    def region_bottom(self):
        # Tests place bboxes well within range; no below-fold rejection.
        return None


def text_field(label, y=10):
    return FieldCandidate(field_id="", label=label, field_type="text", bbox=bbox(y, y + 20))


def radio_field(label, options, y=10):
    cand = FieldCandidate(field_id="", label=label, field_type="radio", bbox=bbox(y, y + 20))
    oy = y + 40
    for opt in options:
        cand.options.append(FieldOption(text=opt, bbox=bbox(oy, oy + 20)))
        oy += 30
    return cand


def submit_field(y=10):
    return FieldCandidate(field_id="submit", label="Submit", field_type="text", bbox=bbox(y, y + 20))


def finalize(cand: FieldCandidate) -> FieldCandidate:
    """Assign the field_id the real grouping would (normalized label)."""
    from form_agent.pipeline.matching import field_id_for

    cand.field_id = field_id_for(cand.label)
    return cand
