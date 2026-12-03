"""Layered configuration and template resolution for Smart-AI.

Smart-AI resolves its runtime settings from two layers:

1. the bundled defaults shipped inside the package
   (``src/smart_ai/defaults/config.example.yaml``); and
2. an optional ``.smartai/config.yaml`` file at the root of the repository
   being processed.

The local file is deep-merged on top of the bundled defaults, so callers only
need to declare the keys they actually want to override. A missing local file
is never an error: the bundled defaults are always used as a fallback.
"""

from __future__ import annotations

import copy
from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml

#: Directory (relative to the repository root) holding local overrides.
CONFIG_DIR_NAME = ".smartai"
#: Name of the local configuration file inside :data:`CONFIG_DIR_NAME`.
CONFIG_FILE_NAME = "config.yaml"
#: Name of the bundled reference configuration resource.
BUNDLED_CONFIG_RESOURCE = "config.example.yaml"
#: Path (relative to ``smart_ai.defaults``) of the bundled spec template.
BUNDLED_TEMPLATE_RESOURCE = "templates/technical_spec.md"
#: Template mode asking the model to structure the specification freely.
TEMPLATE_MODE_FREE = "free"
#: Template mode using the bundled specification template.
TEMPLATE_MODE_DEFAULT = "default"


def _read_bundled_resource(relative_path: str) -> str:
    """Return a UTF-8 text resource bundled inside ``smart_ai.defaults``."""
    resource = files("smart_ai.defaults").joinpath(*relative_path.split("/"))
    return resource.read_text(encoding="utf-8")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into ``base`` without mutating either input.

    Nested mappings are merged key by key; any other value (including lists) is
    replaced entirely by the override.
    """
    merged = copy.deepcopy(base)
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_bundled_defaults() -> dict[str, Any]:
    """Return the packaged default configuration as a plain dictionary."""
    data = yaml.safe_load(_read_bundled_resource(BUNDLED_CONFIG_RESOURCE))
    return data if isinstance(data, dict) else {}


def load_local_config(repo_root: str | Path = ".") -> dict[str, Any]:
    """Return the ``.smartai/config.yaml`` overrides, or ``{}`` when absent.

    This never raises when the file is missing, so the workflow can run against
    any repository, including those that do not configure Smart-AI at all.
    """
    config_path = Path(repo_root) / CONFIG_DIR_NAME / CONFIG_FILE_NAME
    if not config_path.is_file():
        return {}
    data = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def load_config(repo_root: str | Path = ".") -> dict[str, Any]:
    """Return the effective configuration for ``repo_root``.

    The bundled defaults are deep-merged with the local ``.smartai/config.yaml``
    file (local values win).
    """
    return _deep_merge(load_bundled_defaults(), load_local_config(repo_root))


def load_bundled_template() -> str:
    """Return the bundled specification template as a string."""
    return _read_bundled_resource(BUNDLED_TEMPLATE_RESOURCE)


def resolve_template(
    config: dict[str, Any] | None = None,
    repo_root: str | Path = ".",
) -> str | None:
    """Resolve the specification template described by ``config``.

    Args:
        config: An effective configuration mapping (see :func:`load_config`).
        repo_root: Repository root used to resolve custom template paths.

    Returns:
        ``None`` when ``refinement.template`` is ``"free"`` (the model is free
        to structure the specification), the bundled template string when it is
        ``"default"`` (or unset), or the content of the custom template file.

    Raises:
        FileNotFoundError: If a custom template path does not exist.
    """
    refinement = (config or {}).get("refinement")
    if not isinstance(refinement, dict):
        refinement = {}
    template = refinement.get("template") or TEMPLATE_MODE_DEFAULT

    if template == TEMPLATE_MODE_FREE:
        return None
    if template == TEMPLATE_MODE_DEFAULT:
        return load_bundled_template()

    template_path = Path(repo_root) / template
    if not template_path.is_file():
        raise FileNotFoundError(
            f"Custom template {template!r} not found (resolved to {template_path})."
        )
    return template_path.read_text(encoding="utf-8")
