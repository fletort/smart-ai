"""Unit tests for :mod:`smart_ai.utils.config_loader`."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from smart_ai.utils.config_loader import (
    MAX_SKILL_LINES,
    load_bundled_defaults,
    load_bundled_skill,
    load_bundled_template,
    load_config,
    load_local_config,
    resolve_skill,
    resolve_template,
)

STANDARD_SECTIONS = (
    "Target Files",
    "Implementation Plan",
    "Edge Cases & Constraints",
    "Acceptance Criteria",
)


def test_bundled_defaults_expose_expected_keys() -> None:
    defaults = load_bundled_defaults()

    assert defaults["llm"]["provider"] == "openrouter"
    assert "model" in defaults["llm"]
    assert "temperature" in defaults["llm"]
    assert defaults["refinement"]["auto_approve"] is False
    assert defaults["refinement"]["template"] == "default"


def test_bundled_template_contains_standard_sections() -> None:
    template = load_bundled_template()

    for heading in STANDARD_SECTIONS:
        assert heading in template


def test_load_config_without_smartai_dir_falls_back_to_defaults(tmp_path: Path) -> None:
    assert load_local_config(tmp_path) == {}
    assert load_config(tmp_path) == load_bundled_defaults()


def test_load_config_deep_merges_partial_override(tmp_path: Path) -> None:
    smartai_dir = tmp_path / ".smartai"
    smartai_dir.mkdir()
    (smartai_dir / "config.yaml").write_text(
        "llm:\n  model: anthropic/claude-3.5-sonnet\n",
        encoding="utf-8",
    )

    config = load_config(tmp_path)

    # The overridden value wins...
    assert config["llm"]["model"] == "anthropic/claude-3.5-sonnet"
    # ...while sibling keys keep their bundled defaults.
    assert config["llm"]["provider"] == "openrouter"
    assert config["llm"]["temperature"] == load_bundled_defaults()["llm"]["temperature"]
    assert config["refinement"]["auto_approve"] is False


def test_resolve_template_default_returns_bundled_template() -> None:
    config = {"refinement": {"template": "default"}}

    assert resolve_template(config) == load_bundled_template()


def test_resolve_template_missing_config_defaults_to_bundled() -> None:
    assert resolve_template(None) == load_bundled_template()
    assert resolve_template({}) == load_bundled_template()


def test_resolve_template_free_returns_none() -> None:
    assert resolve_template({"refinement": {"template": "free"}}) is None


def test_resolve_template_custom_path(tmp_path: Path) -> None:
    custom = tmp_path / ".smartai" / "templates" / "custom.md"
    custom.parent.mkdir(parents=True)
    custom.write_text("# Custom\n", encoding="utf-8")

    config = {"refinement": {"template": ".smartai/templates/custom.md"}}

    assert resolve_template(config, tmp_path) == "# Custom\n"


def test_resolve_template_missing_custom_path_raises(tmp_path: Path) -> None:
    config = {"refinement": {"template": ".smartai/templates/missing.md"}}

    with pytest.raises(FileNotFoundError):
        resolve_template(config, tmp_path)


def test_load_bundled_skill_keeps_placeholders() -> None:
    skill = load_bundled_skill("refinement")

    assert "{spec}" in skill
    assert "{questions}" in skill


def test_resolve_skill_without_local_override_returns_bundled(tmp_path: Path) -> None:
    assert resolve_skill("refinement", tmp_path) == load_bundled_skill("refinement")


def test_resolve_skill_local_override_wins(tmp_path: Path) -> None:
    skills_dir = tmp_path / ".smartai" / "skills"
    skills_dir.mkdir(parents=True)
    (skills_dir / "refinement.md").write_text("CUSTOM SKILL\n", encoding="utf-8")

    assert resolve_skill("refinement", tmp_path) == "CUSTOM SKILL\n"


def test_resolve_skill_warns_when_oversized(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    skills_dir = tmp_path / ".smartai" / "skills"
    skills_dir.mkdir(parents=True)
    oversized = "\n".join(f"line {index}" for index in range(MAX_SKILL_LINES + 1))
    (skills_dir / "refinement.md").write_text(oversized, encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        resolve_skill("refinement", tmp_path)

    assert "prompt-sobriety" in caplog.text


def test_resolve_skill_accepts_string_repo_root(tmp_path: Path) -> None:
    skills_dir = tmp_path / ".smartai" / "skills"
    skills_dir.mkdir(parents=True)
    (skills_dir / "refinement.md").write_text("CUSTOM SKILL\n", encoding="utf-8")

    assert resolve_skill("refinement", str(tmp_path)) == "CUSTOM SKILL\n"
