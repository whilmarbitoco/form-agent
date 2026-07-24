"""Floating Snipping-Tool-style toolbar for form-agent: visual capture-region
selection, VLM prompt editing (round-trip-saved to config.yml), and
start/stop control for a run. Launched via `python -m form_agent.main --gui`.
"""

from __future__ import annotations

from typing import Any


def launch_gui(
    config,
    persona: dict[str, Any] | None = None,
    config_path: str | None = None,
    allow_submit: bool = False,
    max_steps: int | None = None,
) -> int:
    from .toolbar import ToolbarApp

    app = ToolbarApp(
        config,
        persona=persona or {},
        config_path=config_path,
        allow_submit=allow_submit,
        max_steps=max_steps,
    )
    app.run()
    return 0


__all__ = ["launch_gui"]
