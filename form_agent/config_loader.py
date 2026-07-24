"""Shared config/profile/CLI loading helpers.

Extracted so every entry point (currently form_agent.main) builds a
FormAgentConfig the same way, instead of duplicating the YAML-flatten logic or
cross-importing one entry point from another.
"""

from __future__ import annotations

import os
from typing import Any

from .config import FormAgentConfig
from .exceptions import ConfigurationError


def load_yaml_config(path: str) -> dict[str, Any]:
    """Read a YAML config file into a plain mapping."""
    try:
        import yaml  # type: ignore[import]
    except ImportError as exc:
        raise ConfigurationError("PyYAML is required when using --config.") from exc
    if not os.path.exists(path):
        raise ConfigurationError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ConfigurationError("Config file must be a YAML mapping.")
    return dict(data)


def apply_yaml_config(config: FormAgentConfig, path: str) -> FormAgentConfig:
    """Overlay a YAML file onto an existing config, in place.

    config.example.yml groups settings under capture/read/controller/llm
    sections; those are flattened one level so keys match FormAgentConfig
    fields. Unknown keys are ignored so the file can carry commentary/extra
    sections without breaking loading.
    """
    overrides = load_yaml_config(path)
    flat: dict[str, Any] = {}
    for key, value in overrides.items():
        if isinstance(value, dict):
            flat.update(value)
        else:
            flat[key] = value

    for key, value in flat.items():
        if not hasattr(config, key):
            continue
        if key == "vlm_api_key" and value is None:
            # `vlm_api_key: null` means "no override" — it must not clobber a
            # key already loaded from an env var — unlike other nullable fields
            # where null is a real value (e.g. screenshot_dir: null disables
            # screenshot logging).
            continue
        if key == "screenshot_region" and isinstance(value, (list, tuple)):
            value = tuple(int(v) for v in value)
        setattr(config, key, value)
    return config


def parse_region(region: str) -> tuple[int, int, int, int]:
    """Parse a 'left,top,width,height' CLI string into a 4-int tuple."""
    parts = region.split(",")
    if len(parts) != 4:
        raise ConfigurationError("--region must be 'left,top,width,height'")
    try:
        return tuple(int(p.strip()) for p in parts)  # type: ignore[return-value]
    except ValueError as exc:
        raise ConfigurationError("--region values must be integers") from exc
