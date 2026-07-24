"""CLI entry point for form-agent.

Drives the joy-agent-backed FormFillingPipeline (fast-path routing + full-form
completion loop):

    python -m form_agent.main --config config.yml --profile profile.json
    python -m form_agent.main --config config.yml --profile profile.json --allow-submit
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from typing import Any, Sequence

from .config import FormAgentConfig
from .config_loader import apply_yaml_config, parse_region
from .exceptions import ConfigurationError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m form_agent.main",
        description="Read a visible web form from the screen and fill it.",
    )
    parser.add_argument("--profile", default=None, help="Path to a JSON persona/answers profile.")
    parser.add_argument("--config", dest="config_path", default=None, help="Path to YAML config.")
    parser.add_argument(
        "--region", default=None, help="Capture region as 'left,top,width,height'."
    )
    parser.add_argument(
        "--window-title",
        default=None,
        help=(
            "Track a window by title substring instead of a fixed region — "
            "re-located and raised to the foreground on every capture, so an "
            "overlapping window can't get captured along with it. Requires "
            "pywin32 (pip install form-agent[windows])."
        ),
    )
    parser.add_argument(
        "--no-ocr",
        dest="no_ocr",
        action="store_true",
        help="Disable OCR and rely on the VLM for reading.",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after this many scan cycles.")
    parser.add_argument(
        "--allow-submit",
        action="store_true",
        help="Click submit once the form is complete (off by default; PRD non-goal).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Log per-line OCR/field detail (DEBUG) instead of the default one-line-per-scan summary.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help=(
            "Open a floating always-on-top toolbar for visual capture-region "
            "selection and VLM prompt editing instead of running headlessly. "
            "Requires ruamel.yaml to save changes back to --config "
            "(pip install form-agent[gui])."
        ),
    )
    parser.add_argument(
        "--verify-modal",
        action="store_true",
        help=(
            "Testing aid, not a general capability: after a successful "
            "--allow-submit run, OCR whatever's now on screen and cross-check "
            "it against a completion modal's own answered/unanswered "
            "breakdown (e.g. test_form_random.html's 'Form Summary' modal). "
            "No-op if the run didn't submit, or the form has no such modal."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ns = build_parser().parse_args(list(argv) if argv is not None else None)
    if ns.verbose:
        logging.getLogger("form_agent").setLevel(logging.DEBUG)

    config = FormAgentConfig.from_env()
    persona: dict[str, Any] = {}

    try:
        if ns.config_path:
            config = apply_yaml_config(config, str(ns.config_path))
        if ns.profile:
            config, persona = FormAgentConfig.load_profile(str(ns.profile), base=config)
        if ns.region:
            config = replace(config, screenshot_region=parse_region(str(ns.region)))
        if ns.window_title:
            config = replace(config, capture_window_title=str(ns.window_title))
    except ConfigurationError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if ns.no_ocr:
        config = replace(config, ocr_enabled=False)

    if ns.gui:
        # Imported here so --help/headless runs don't require tkinter.
        from .gui import launch_gui

        return launch_gui(
            config,
            persona=persona,
            config_path=ns.config_path,
            allow_submit=ns.allow_submit,
            max_steps=ns.max_steps,
        )

    # Imported here so --help works without httpx/pyautogui installed.
    from .pipeline import FormFillingPipeline

    pipe = FormFillingPipeline.from_config(
        config, persona=persona, allow_submit=ns.allow_submit, max_steps=ns.max_steps
    )
    pipe.start_kill_switch()
    report = pipe.run()
    logging.info(
        "Done: %s | steps=%d answered=%d skipped=%d unreachable=%d scrolls=%d errors=%d submitted=%s",
        report.stopped_reason,
        report.steps,
        report.answered,
        report.skipped,
        report.unreachable,
        report.scrolls,
        report.errors,
        report.submitted,
    )
    for record in report.field_ledger:
        detail = f" -> {record.value}" if record.value else ""
        logging.info("  [%s] %s%s", record.status, record.label, detail)

    if ns.verify_modal and report.submitted:
        from .pipeline import qa

        image = pipe.services.capture()
        lines = pipe.services.raw_text_lines(image)
        discrepancies = qa.verify_against_modal(lines, report.field_ledger)
        if discrepancies:
            logging.warning("QA check found %d discrepancy(ies) vs. the modal:", len(discrepancies))
            for d in discrepancies:
                logging.warning(
                    "  %s: agent says %s, modal says %s", d.label, d.agent_status, d.modal_status
                )
        else:
            logging.info("QA check passed: agent's report matches the modal.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
