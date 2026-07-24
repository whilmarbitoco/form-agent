"""Round-trip-safe persistence of GUI-editable config.yml values.

Plain PyYAML (used by config_loader.py for reading) discards comments on a
load-modify-dump round trip, which would destroy a hand-commented file like
config.example.yml the first time someone saved from the floating toolbar.
ruamel.yaml's round-trip mode preserves comments/formatting for everything it
doesn't touch, so it's used here instead — lazily imported (optional [gui]
extra) since headless CLI runs never need it.
"""

from __future__ import annotations

import os
from typing import Any

# Mirrors config_loader.apply_yaml_config's section flattening, in reverse,
# scoped to the fields the floating toolbar actually edits.
SECTION_BY_KEY = {
    "vlm_system_prompt": "llm",
    "screenshot_region": "capture",
    "capture_window_title": "capture",
}


def _yaml():
    try:
        from ruamel.yaml import YAML
    except ImportError as exc:
        raise ImportError(
            "Saving config.yml from the floating toolbar requires ruamel.yaml. "
            "Install it with: pip install form-agent[gui]"
        ) from exc
    yaml = YAML(typ="rt")
    yaml.preserve_quotes = True
    yaml.indent(mapping=2, sequence=4, offset=2)
    return yaml


def update_yaml_value(path: str, key: str, value: Any) -> None:
    """Set `key` (under its known section) to `value` in the YAML file at
    `path`, preserving every other key's comments/formatting. Creates the
    file/section if missing."""
    from ruamel.yaml.comments import CommentedMap, CommentedSeq
    from ruamel.yaml.scalarstring import LiteralScalarString

    yaml = _yaml()
    section_name = SECTION_BY_KEY[key]

    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.load(fh)
        if data is None:
            data = CommentedMap()
    else:
        data = CommentedMap()

    if section_name not in data or not isinstance(data[section_name], dict):
        data[section_name] = CommentedMap()
    section = data[section_name]

    if key == "vlm_system_prompt":
        section[key] = LiteralScalarString(str(value))
    elif key == "screenshot_region":
        seq = CommentedSeq(int(v) for v in value)
        seq.fa.set_flow_style()
        section[key] = seq
    else:
        section[key] = value

    with open(path, "w", encoding="utf-8") as fh:
        yaml.dump(data, fh)


def save_gui_overrides(
    path: str,
    *,
    vlm_system_prompt: str | None = None,
    screenshot_region: tuple[int, int, int, int] | None = None,
    capture_window_title: str | None = None,
) -> None:
    """Persist whichever of the floating toolbar's editable fields changed."""
    if vlm_system_prompt is not None:
        update_yaml_value(path, "vlm_system_prompt", vlm_system_prompt)
    if screenshot_region is not None:
        update_yaml_value(path, "screenshot_region", screenshot_region)
    if capture_window_title is not None:
        update_yaml_value(path, "capture_window_title", capture_window_title)
