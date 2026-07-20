"""CLI entry point for form-agent."""

from __future__ import annotations

import sys
import argparse
import time
from typing import Any, Sequence

from .config import FormAgentConfig
from .exceptions import ConfigurationError
from .form_agent import FormAgent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m form_agent.main",
        description="Read visible web forms from the screen and fill them.",
    )
    parser.add_argument(
        "--profile",
        dest="profile",
        default=None,
        help="Path to an active JSON profile.",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--region",
        dest="region",
        default=None,
        help="Capture region as 'left,top,width,height'.",
    )
    parser.add_argument(
        "--no-ocr",
        dest="no_ocr",
        action="store_true",
        help="Disable PaddleOCR and use VLM-only mode.",
    )
    parser.add_argument(
        "--step",
        dest="step_mode",
        action="store_true",
        help="Run once and exit.",
    )
    return parser


def load_yaml_config(path: str) -> dict[str, Any]:
    try:
        import yaml  # type: ignore[import]
    except ImportError as exc:
        raise ConfigurationError(
            "PyYAML is required when using --config."
        ) from exc
    import os
    if not os.path.exists(path):
        raise ConfigurationError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigurationError("Config file must be a YAML mapping.")
    return dict(data)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    namespace = parser.parse_args(list(argv) if argv is not None else None)

    config = FormAgentConfig.from_env()
    persona: dict[str, Any] = {}

    if getattr(namespace, "config_path", None):
        overrides = load_yaml_config(str(namespace.config_path))
        for key, value in overrides.items():
            if not hasattr(config, key):
                continue
            setattr(config, key, value)

    if getattr(namespace, "profile", None):
        try:
            config, persona = FormAgentConfig.load_profile(str(namespace.profile))
        except ConfigurationError as exc:
            print(str(exc), file=sys.stderr)
            return 2

    if getattr(namespace, "region", None):
        parts = str(namespace.region).split(",")
        if len(parts) != 4:
            print("--region must be 'left,top,width,height'", file=sys.stderr)
            return 2
        try:
            region_vals = tuple(int(p.strip()) for p in parts)
        except ValueError:
            print("--region values must be integers", file=sys.stderr)
            return 2
        config = FormAgentConfig(
            screenshot_region=region_vals,
            ocr_language=config.ocr_language,
            vlm_endpoint=config.vlm_endpoint,
            vlm_api_key=config.vlm_api_key,
            vlm_model=config.vlm_model,
            action_delay_seconds=config.action_delay_seconds,
            human_move_duration=config.human_move_duration,
            paddle_ocr_enabled=config.paddle_ocr_enabled and not getattr(namespace, "no_ocr", False),
            profile_path=config.profile_path,
            max_read_attempts=config.max_read_attempts,
            read_attempt_delay=config.read_attempt_delay,
        )
    elif getattr(namespace, "no_ocr", False):
        config = FormAgentConfig(
            screenshot_region=config.screenshot_region,
            ocr_language=config.ocr_language,
            vlm_endpoint=config.vlm_endpoint,
            vlm_api_key=config.vlm_api_key,
            vlm_model=config.vlm_model,
            action_delay_seconds=config.action_delay_seconds,
            human_move_duration=config.human_move_duration,
            paddle_ocr_enabled=False,
            profile_path=config.profile_path,
            max_read_attempts=config.max_read_attempts,
            read_attempt_delay=config.read_attempt_delay,
        )

    agent = FormAgent(config=config, persona=persona)
    if getattr(namespace, "step_mode", False):
        pass
    agent.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
