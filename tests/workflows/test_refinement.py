"""Unit tests for :mod:`smart_ai.workflows.refinement`."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx

from smart_ai.utils.config_loader import load_bundled_defaults
from smart_ai.utils.llm_client import DEFAULT_MAX_TOOL_TURNS, BaseLLMClient
from smart_ai.workflows import refinement
from smart_ai.workflows.refinement import (
    EMPTY_GOAL_QUESTIONS,
    GENERATED_BLOCK_END,
    GENERATED_BLOCK_START,
    GOAL_HEADING,
    LABEL_NEEDS_HUMAN_REVIEW,
    LABEL_NEEDS_REFINEMENT,
    LABEL_NEEDS_TRIAGE,
    MIN_GOAL_CHARS,
    QUESTIONS_HEADING,
    SPEC_HEADING,
    EmptyRefinementError,
    RefinementHeadings,
    RefinementOutcome,
    _resolve_max_tool_turns,
    _resolve_min_goal_chars,
    build_system_prompt,
    build_user_prompt,
    extract_goal,
    gather_repository_context,
    has_actionable_intent,
    parse_refinement_response,
    resolve_headings,
    run_refinement,
    strip_generated_sections,
)

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"

GOAL = "## Goal\n\nBuild the thing that matters.\n"

SPEC_RESPONSE = (
    "## Technical Specification\n\n"
    "### 1. Target Files\n\n- src/thing.py\n\n"
    "### 2. Implementation Plan\n\n1. Do it.\n\n"
    "### 3. Edge Cases & Constraints\n\n- none\n\n"
    "### 4. Acceptance Criteria\n\n- [ ] works\n\n"
    "ESTIMATED_SIZE: M\n"
)

QUESTIONS_RESPONSE = (
    "## Open Questions\n\n1. Which database?\n2. Which auth?\n\n"
    "NEEDS_CLARIFICATION: true\n"
)


class FakeGitHubClient:
    """In-memory stand-in for the GitHub client used by refinement."""

    def __init__(
        self,
        issue: dict[str, Any],
        comments: list[dict[str, Any]] | None = None,
    ) -> None:
        self._issue = issue
        self._comments = comments or []
        self.updated_bodies: list[str] = []
        self.added_labels: list[str] = []
        self.removed_labels: list[str] = []
        self.calls: list[tuple[str, str]] = []

    def get_issue(self, issue_number: int) -> dict[str, Any]:
        return self._issue

    def get_issue_comments(self, issue_number: int) -> list[dict[str, Any]]:
        return self._comments

    def update_issue(
        self,
        issue_number: int,
        body: str | None = None,
        issue_type: str | None = None,
    ) -> dict[str, Any]:
        assert body is not None
        self.updated_bodies.append(body)
        self._issue = {**self._issue, "body": body}
        return self._issue

    def add_label(self, issue_number: int, label: str) -> None:
        self.added_labels.append(label)
        self.calls.append(("add_label", label))

    def remove_label(self, issue_number: int, label: str) -> None:
        self.removed_labels.append(label)
        self.calls.append(("remove_label", label))


class RecordingLLMClient(BaseLLMClient):
    """LLM stub returning a canned answer and recording the tool-enabled call."""

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls: list[tuple[str, str]] = []
        self.tools: list[dict[str, Any]] = []
        self.tool_executor: Callable[[str, dict[str, Any]], str] | None = None
        self.max_turns: list[int] = []

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self.response

    def generate_with_tools(
        self,
        system_prompt: str,
        user_prompt: str,
        tools: list[dict[str, Any]],
        tool_executor: Callable[[str, dict[str, Any]], str],
        max_turns: int = DEFAULT_MAX_TOOL_TURNS,
    ) -> str:
        self.calls.append((system_prompt, user_prompt))
        self.tools = tools
        self.tool_executor = tool_executor
        self.max_turns.append(max_turns)
        return self.response


def _issue(
    body: str = GOAL,
    labels: list[str] | None = None,
    title: str = "",
) -> dict[str, Any]:
    names = labels if labels is not None else [LABEL_NEEDS_REFINEMENT]
    return {
        "number": 5,
        "title": title,
        "body": body,
        "labels": [{"name": name} for name in names],
    }


def _write_config(repo_root: Path, body: str) -> None:
    smartai = repo_root / ".smartai"
    smartai.mkdir(exist_ok=True)
    (smartai / "config.yaml").write_text(body, encoding="utf-8")


def test_extract_goal_returns_section_without_separator() -> None:
    body = "## Goal\n\nBuild it.\n\n---\n\n## Technical Specification\n\nold\n"

    assert extract_goal(body) == "Build it."


def test_extract_goal_missing_returns_empty() -> None:
    assert extract_goal("## Notes\n\nhi\n") == ""


def test_strip_generated_sections_preserves_human_content() -> None:
    body = (
        "## Goal\n\nBuild it.\n\n"
        "## Technical Specification\n\n### 1. Target Files\n- old.py\n\n"
        "## Open Questions\n\n1. old?\n\n"
        "## Notes\n\nKeep me.\n"
    )

    result = strip_generated_sections(body)

    assert "## Goal" in result
    assert "Keep me." in result
    assert SPEC_HEADING not in result
    assert QUESTIONS_HEADING not in result
    assert "old.py" not in result


def test_parse_spec_response_strips_footer_and_keeps_heading() -> None:
    result = parse_refinement_response(SPEC_RESPONSE)

    assert result.needs_clarification is False
    assert result.estimated_size == "M"
    assert result.section.startswith(SPEC_HEADING)
    assert "ESTIMATED_SIZE" not in result.section


def test_parse_clarification_response_sets_flag() -> None:
    result = parse_refinement_response(QUESTIONS_RESPONSE)

    assert result.needs_clarification is True
    assert result.estimated_size is None
    assert result.section.startswith(QUESTIONS_HEADING)
    assert "NEEDS_CLARIFICATION" not in result.section


def test_parse_response_normalises_missing_heading() -> None:
    result = parse_refinement_response(
        "### 1. Target Files\n- a.py\n\nESTIMATED_SIZE: S\n"
    )

    assert result.section.startswith(SPEC_HEADING)
    assert result.estimated_size == "S"


def test_parse_response_rejects_invalid_size() -> None:
    result = parse_refinement_response(
        "## Technical Specification\n\nx\n\nESTIMATED_SIZE: HUGE\n"
    )

    assert result.estimated_size is None


def test_parse_response_accepts_lowercase_size() -> None:
    result = parse_refinement_response(
        "## Technical Specification\n\nx\n\nESTIMATED_SIZE: l\n"
    )

    assert result.estimated_size == "L"


def test_parse_response_tolerates_backticks_around_footer() -> None:
    result = parse_refinement_response(
        "## Technical Specification\n\nx\n\n`ESTIMATED_SIZE: XL`\n"
    )

    assert result.estimated_size == "XL"
    assert "ESTIMATED_SIZE" not in result.section


def test_gather_repository_context_includes_tree_and_agents(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "AGENTS.md").write_text("# Rules\nBe nice.\n", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "ignored.py").write_text("nope\n", encoding="utf-8")

    context = gather_repository_context(tmp_path)

    assert "src/mod.py" in context
    assert "Be nice." in context
    assert ".venv" not in context


def test_build_user_prompt_includes_template() -> None:
    prompt = build_user_prompt(
        goal="Goal text", comments=[], context="ctx", template="TEMPLATE"
    )

    assert "TEMPLATE" in prompt
    assert "Goal text" in prompt
    assert "Follow this structure exactly" in prompt


def test_build_user_prompt_free_mode_renders_comments() -> None:
    prompt = build_user_prompt(
        goal="Goal text",
        comments=[{"user": {"login": "alice"}, "body": "hi"}],
        context="ctx",
        template=None,
    )

    assert "No template is imposed" in prompt
    assert "@alice: hi" in prompt


def test_run_refinement_aborts_without_trigger_label(tmp_path: Path) -> None:
    github = FakeGitHubClient(_issue(labels=[LABEL_NEEDS_TRIAGE]))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.aborted is True
    assert outcome.target_status is None
    assert github.updated_bodies == []
    assert github.added_labels == []
    assert github.removed_labels == []
    assert llm.calls == []


def test_run_refinement_routes_to_human_review_by_default(tmp_path: Path) -> None:
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.aborted is False
    assert outcome.target_status == LABEL_NEEDS_HUMAN_REVIEW
    assert outcome.size_label == "size:M"
    assert github.added_labels == ["size:M", LABEL_NEEDS_HUMAN_REVIEW]
    assert LABEL_NEEDS_REFINEMENT in github.removed_labels
    body = github.updated_bodies[-1]
    assert "## Goal" in body
    assert body.count(SPEC_HEADING) == 1
    assert "ESTIMATED_SIZE" not in body


def test_run_refinement_auto_approve_routes_to_needs_triage(tmp_path: Path) -> None:
    _write_config(tmp_path, "refinement:\n  auto_approve: true\n")
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.target_status == LABEL_NEEDS_TRIAGE
    assert LABEL_NEEDS_HUMAN_REVIEW not in github.added_labels


def test_run_refinement_open_questions_route_to_human_review(tmp_path: Path) -> None:
    _write_config(tmp_path, "refinement:\n  auto_approve: true\n")
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(QUESTIONS_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.needs_clarification is True
    assert outcome.target_status == LABEL_NEEDS_HUMAN_REVIEW
    assert outcome.size_label is None
    body = github.updated_bodies[-1]
    assert QUESTIONS_HEADING in body
    assert "NEEDS_CLARIFICATION" not in body
    assert all(not label.startswith("size:") for label in github.added_labels)


def test_run_refinement_missing_size_skips_label(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient("## Technical Specification\n\nNo footer here.\n")

    with caplog.at_level(logging.WARNING):
        outcome = run_refinement(
            5, repo_root=tmp_path, github_client=github, llm_client=llm
        )

    assert outcome.size_label is None
    assert all(not label.startswith("size:") for label in github.added_labels)
    assert outcome.target_status == LABEL_NEEDS_HUMAN_REVIEW
    assert "No valid ESTIMATED_SIZE" in caplog.text


def test_run_refinement_malformed_size_skips_label(tmp_path: Path) -> None:
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(
        "## Technical Specification\n\nx\n\nESTIMATED_SIZE: GIGANTIC\n"
    )

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.size_label is None
    assert all(not label.startswith("size:") for label in github.added_labels)


def test_run_refinement_replaces_existing_sections_on_rerun(tmp_path: Path) -> None:
    existing = (
        "## Goal\n\nBuild the feature that matters.\n\n---\n\n"
        "## Open Questions\n\n1. Old question?\n\n"
        "## Technical Specification\n\n### 1. Target Files\n- stale.py\n"
    )
    github = FakeGitHubClient(_issue(body=existing))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.aborted is False
    body = github.updated_bodies[-1]
    assert body.count(SPEC_HEADING) == 1
    assert QUESTIONS_HEADING not in body
    assert "stale.py" not in body
    assert "Old question?" not in body
    assert "Build the feature that matters." in body


def test_run_refinement_replaces_stale_size_label(tmp_path: Path) -> None:
    github = FakeGitHubClient(_issue(labels=[LABEL_NEEDS_REFINEMENT, "size:S"]))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.size_label == "size:M"
    assert "size:S" in github.removed_labels
    assert github.added_labels[0] == "size:M"


def test_run_refinement_uses_bundled_default_template(tmp_path: Path) -> None:
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)

    _, user_prompt = llm.calls[0]
    assert "Target Files" in user_prompt
    assert "Acceptance Criteria" in user_prompt


def test_run_refinement_uses_custom_template(tmp_path: Path) -> None:
    template = tmp_path / ".smartai" / "templates" / "custom.md"
    template.parent.mkdir(parents=True)
    template.write_text("## Custom Section\n\nCUSTOM-MARKER\n", encoding="utf-8")
    _write_config(tmp_path, "refinement:\n  template: .smartai/templates/custom.md\n")
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)

    _, user_prompt = llm.calls[0]
    assert "CUSTOM-MARKER" in user_prompt


def test_run_refinement_free_template(tmp_path: Path) -> None:
    _write_config(tmp_path, "refinement:\n  template: free\n")
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)

    _, user_prompt = llm.calls[0]
    assert "No template is imposed" in user_prompt


@respx.mock
def test_run_refinement_resolves_openrouter_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    route = respx.post(CHAT_URL).mock(
        return_value=httpx.Response(
            200,
            json={"choices": [{"message": {"content": SPEC_RESPONSE}}], "usage": {}},
        )
    )
    github = FakeGitHubClient(_issue())

    outcome = run_refinement(5, repo_root=tmp_path, github_client=github)

    assert route.called
    assert outcome.size_label == "size:M"
    assert outcome.target_status == LABEL_NEEDS_HUMAN_REVIEW


def test_main_parses_issue_number_and_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run_refinement(
        issue_number: int,
        *,
        repo_root: str = ".",
        github_client: Any = None,
        llm_client: Any = None,
    ) -> RefinementOutcome:
        captured["issue_number"] = issue_number
        captured["repo_root"] = repo_root
        return RefinementOutcome(False, None, LABEL_NEEDS_TRIAGE, "size:M", False)

    monkeypatch.setattr(refinement, "run_refinement", fake_run_refinement)

    exit_code = refinement.main(["--issue-number", "42", "--repo-root", "/tmp/repo"])

    assert exit_code == 0
    assert captured == {"issue_number": 42, "repo_root": "/tmp/repo"}


def test_main_reads_issue_number_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ISSUE_NUMBER", "7")
    captured: dict[str, Any] = {}

    def fake_run_refinement(
        issue_number: int,
        *,
        repo_root: str = ".",
        github_client: Any = None,
        llm_client: Any = None,
    ) -> RefinementOutcome:
        captured["issue_number"] = issue_number
        return RefinementOutcome(False, None, LABEL_NEEDS_TRIAGE, "size:M", False)

    monkeypatch.setattr(refinement, "run_refinement", fake_run_refinement)

    assert refinement.main([]) == 0
    assert captured["issue_number"] == 7


def test_main_errors_without_issue_number(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ISSUE_NUMBER", raising=False)

    with pytest.raises(SystemExit):
        refinement.main([])


def test_extract_goal_ignores_fenced_headings() -> None:
    body = (
        "## Goal\n\n"
        "Use this snippet:\n\n"
        "```\n## Technical Specification\n```\n\n"
        "Real goal end.\n"
    )

    goal = extract_goal(body)

    assert "Real goal end." in goal
    # The fenced example is part of the goal, not a section boundary.
    assert "## Technical Specification" in goal


def test_strip_generated_sections_ignores_fenced_headings() -> None:
    body = (
        "## Goal\n\n"
        "```\n## Technical Specification\n```\n\n"
        "Human note.\n\n"
        "## Technical Specification\n\n### 1. Target Files\n- stale.py\n"
    )

    result = strip_generated_sections(body)

    assert "Human note." in result
    assert "stale.py" not in result
    assert "```\n## Technical Specification\n```" in result


def test_parse_response_demotes_inner_headings() -> None:
    text = (
        "## Technical Specification\n\n### 1. Target Files\n\n"
        "## Implementation Plan\n\nsteps\n\nESTIMATED_SIZE: M\n"
    )

    result = parse_refinement_response(text)

    assert result.section.startswith(SPEC_HEADING)
    headings = result.section.splitlines()
    assert "## Implementation Plan" not in headings
    assert "### Implementation Plan" in headings
    assert result.estimated_size == "M"


def test_run_refinement_demotes_then_replaces_on_rerun(tmp_path: Path) -> None:
    llm = RecordingLLMClient(
        "## Technical Specification\n\n### 1. Target Files\n- old.py\n\n"
        "## Implementation Plan\n\nold steps\n\nESTIMATED_SIZE: M\n"
    )
    github = FakeGitHubClient(_issue())

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)
    first_body = github.updated_bodies[-1]
    assert "## Implementation Plan" not in first_body.splitlines()
    assert "### Implementation Plan" in first_body.splitlines()

    github2 = FakeGitHubClient(_issue(body=first_body))
    llm2 = RecordingLLMClient(
        "## Technical Specification\n\n### 1. Target Files\n- new.py\n\n"
        "## Implementation Plan\n\nnew steps\n\nESTIMATED_SIZE: S\n"
    )

    run_refinement(5, repo_root=tmp_path, github_client=github2, llm_client=llm2)
    second_body = github2.updated_bodies[-1]
    assert second_body.count(SPEC_HEADING) == 1
    assert "old.py" not in second_body
    assert "old steps" not in second_body
    assert "new.py" in second_body
    assert "new steps" in second_body


def test_run_refinement_aborts_before_resolving_missing_template(
    tmp_path: Path,
) -> None:
    _write_config(tmp_path, "refinement:\n  template: .smartai/templates/missing.md\n")
    github = FakeGitHubClient(_issue(labels=[LABEL_NEEDS_TRIAGE]))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.aborted is True
    assert github.updated_bodies == []
    assert llm.calls == []


def test_run_refinement_includes_previous_questions(tmp_path: Path) -> None:
    existing = (
        "## Goal\n\nBuild the feature that matters.\n\n"
        "## Open Questions\n\n1. Which database?\n"
    )
    github = FakeGitHubClient(_issue(body=existing))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)

    _, user_prompt = llm.calls[0]
    assert "# Previous open questions" in user_prompt
    assert "Which database?" in user_prompt


def test_run_refinement_clears_obsolete_status(tmp_path: Path) -> None:
    _write_config(tmp_path, "refinement:\n  auto_approve: true\n")
    github = FakeGitHubClient(
        _issue(labels=[LABEL_NEEDS_REFINEMENT, LABEL_NEEDS_HUMAN_REVIEW])
    )
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.target_status == LABEL_NEEDS_TRIAGE
    assert LABEL_NEEDS_HUMAN_REVIEW in github.removed_labels
    assert LABEL_NEEDS_TRIAGE in github.added_labels


def test_run_refinement_attaches_destination_before_removing_trigger(
    tmp_path: Path,
) -> None:
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)

    add_index = github.calls.index(("add_label", LABEL_NEEDS_HUMAN_REVIEW))
    remove_index = github.calls.index(("remove_label", LABEL_NEEDS_REFINEMENT))
    assert add_index < remove_index


def test_parse_open_questions_heading_is_clarification() -> None:
    result = parse_refinement_response("## Open Questions\n\n1. Which database?\n")

    assert result.needs_clarification is True
    assert result.section.startswith(QUESTIONS_HEADING)
    assert result.estimated_size is None


def test_parse_ignores_fenced_metadata_examples() -> None:
    text = (
        "## Technical Specification\n\n"
        "Example footer:\n\n"
        "```\nESTIMATED_SIZE: XS\nNEEDS_CLARIFICATION: true\n```\n\n"
        "### 1. Target Files\n\n- a.py\n\n"
        "ESTIMATED_SIZE: XXL\n"
    )

    result = parse_refinement_response(text)

    assert result.needs_clarification is False
    assert result.estimated_size == "XXL"
    assert "```\nESTIMATED_SIZE: XS\nNEEDS_CLARIFICATION: true\n```" in result.section


def test_parse_ignores_mid_document_footer_samples() -> None:
    text = (
        "## Technical Specification\n\n"
        "ESTIMATED_SIZE: XS\n\n"
        "### 1. Target Files\n\n- a.py\n\n"
        "ESTIMATED_SIZE: L\n"
    )

    result = parse_refinement_response(text)

    assert result.estimated_size == "L"
    assert "ESTIMATED_SIZE: XS" in result.section


@pytest.mark.parametrize("value", ['"true"', '"false"', "1", "0"])
def test_auto_approve_requires_boolean_true(tmp_path: Path, value: str) -> None:
    _write_config(tmp_path, f"refinement:\n  auto_approve: {value}\n")
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.target_status == LABEL_NEEDS_HUMAN_REVIEW


def test_run_refinement_includes_issue_title(tmp_path: Path) -> None:
    github = FakeGitHubClient(_issue(title="Add retry to uploader"))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)

    _, user_prompt = llm.calls[0]
    assert "# Issue Title" in user_prompt
    assert "Add retry to uploader" in user_prompt


def test_run_refinement_routes_questions_without_footer_to_human_review(
    tmp_path: Path,
) -> None:
    _write_config(tmp_path, "refinement:\n  auto_approve: true\n")
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient("## Open Questions\n\n1. Which database?\n")

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.needs_clarification is True
    assert outcome.target_status == LABEL_NEEDS_HUMAN_REVIEW
    assert all(not label.startswith("size:") for label in github.added_labels)


def test_strip_preserves_indented_headings() -> None:
    body = (
        "## Goal\n\nBuild.\n\n"
        "## Technical Specification\n\n### 1. Target Files\n- stale.py\n\n"
        "   ## Notes\n\nKeep me.\n"
    )

    result = strip_generated_sections(body)

    assert "## Notes" in result
    assert "Keep me." in result
    assert "stale.py" not in result


def test_strip_replaces_section_with_closing_hashes() -> None:
    body = (
        "## Goal\n\nBuild.\n\n"
        "## Technical Specification ##\n\n### 1. Target Files\n- stale.py\n"
    )

    result = strip_generated_sections(body)

    assert "stale.py" not in result
    assert "Technical Specification" not in result
    assert "Build." in result


def test_parse_demotes_indented_inner_headings() -> None:
    text = (
        "## Technical Specification\n\n### 1. Target Files\n\n"
        "  ## Implementation Plan\n\nsteps\n\nESTIMATED_SIZE: M\n"
    )

    result = parse_refinement_response(text)

    headings = result.section.splitlines()
    assert "  ### Implementation Plan" in headings
    assert "  ## Implementation Plan" not in headings


@pytest.mark.parametrize(
    "text",
    ["ESTIMATED_SIZE: M\n", "## Technical Specification\n", "## Open Questions\n"],
)
def test_parse_rejects_empty_response(text: str) -> None:
    with pytest.raises(EmptyRefinementError):
        parse_refinement_response(text)


def test_run_refinement_aborts_on_empty_response(tmp_path: Path) -> None:
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient("ESTIMATED_SIZE: M\n")

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.aborted is True
    assert github.updated_bodies == []
    assert github.added_labels == []
    assert github.removed_labels == []


class _EditingGitHubClient(FakeGitHubClient):
    """Fake whose body changes on the second fetch (simulates a human edit)."""

    def __init__(self, issue: dict[str, Any]) -> None:
        super().__init__(issue)
        self._gets = 0

    def get_issue(self, issue_number: int) -> dict[str, Any]:
        self._gets += 1
        if self._gets >= 2:
            return {**self._issue, "body": "## Goal\n\nEDITED by a human.\n"}
        return self._issue


def test_run_refinement_aborts_on_concurrent_edit(tmp_path: Path) -> None:
    github = _EditingGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.aborted is True
    assert "changed during refinement" in (outcome.abort_reason or "")
    assert github.updated_bodies == []
    assert github.added_labels == []
    assert github.removed_labels == []


def test_resolve_headings_derives_spec_from_template() -> None:
    headings = resolve_headings({}, "## Functional Spec\n\n### A\n")

    assert headings.spec == "## Functional Spec"
    assert headings.goal == GOAL_HEADING
    assert headings.questions == QUESTIONS_HEADING


def test_resolve_headings_free_mode_uses_default() -> None:
    assert resolve_headings({}, None).spec == SPEC_HEADING


def test_resolve_headings_reads_config_overrides() -> None:
    config = {
        "refinement": {
            "headings": {
                "goal": "## Objective",
                "spec": "## Functional Spec",
                "questions": "## Questions",
            }
        }
    }

    headings = resolve_headings(config, None)

    assert headings == RefinementHeadings(
        goal="## Objective", spec="## Functional Spec", questions="## Questions"
    )


def test_default_headings_match_bundled_config() -> None:
    bundled = load_bundled_defaults()["refinement"]["headings"]

    assert bundled["goal"] == GOAL_HEADING
    assert bundled["spec"] == SPEC_HEADING
    assert bundled["questions"] == QUESTIONS_HEADING


def test_run_refinement_wraps_generated_block_in_markers(tmp_path: Path) -> None:
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)

    body = github.updated_bodies[-1]
    assert GENERATED_BLOCK_START in body
    assert GENERATED_BLOCK_END in body


def test_strip_removes_marked_block_regardless_of_heading() -> None:
    body = (
        "## Goal\n\nBuild.\n\n"
        f"{GENERATED_BLOCK_START}\n## Whatever Heading\n\nold\n{GENERATED_BLOCK_END}\n"
    )

    result = strip_generated_sections(body)

    assert "old" not in result
    assert "Whatever Heading" not in result
    assert "Build." in result


def test_strip_prefers_markers_over_heading_fallback() -> None:
    body = (
        "## Goal\n\nBuild.\n\n"
        "## Technical Specification\n\nhuman written\n\n"
        f"{GENERATED_BLOCK_START}\n## Technical Specification\n\ngenerated\n"
        f"{GENERATED_BLOCK_END}\n"
    )

    result = strip_generated_sections(body)

    assert "human written" in result
    assert "generated" not in result


def test_strip_preserves_unmatched_opening_marker() -> None:
    body = (
        "## Goal\n\nBuild.\n\n"
        f"{GENERATED_BLOCK_START}\n## Technical Specification\n\nhuman text\n"
    )

    result = strip_generated_sections(body)

    assert GENERATED_BLOCK_START in result
    assert "human text" in result
    assert "Build." in result


def test_strip_preserves_unmatched_closing_marker() -> None:
    body = f"## Goal\n\nBuild.\n\n{GENERATED_BLOCK_END}\n\nmore\n"

    result = strip_generated_sections(body)

    assert GENERATED_BLOCK_END in result
    assert "more" in result


def test_strip_ignores_markers_inside_fences() -> None:
    body = (
        "## Goal\n\nBuild.\n\n"
        "```\n"
        f"{GENERATED_BLOCK_START}\nkept example\n{GENERATED_BLOCK_END}\n"
        "```\n"
    )

    result = strip_generated_sections(body)

    assert "kept example" in result
    assert GENERATED_BLOCK_START in result


def test_run_refinement_custom_template_heading_preserved_and_replaced(
    tmp_path: Path,
) -> None:
    template = tmp_path / ".smartai" / "templates" / "custom.md"
    template.parent.mkdir(parents=True)
    template.write_text("## Functional Spec\n\n### 1. Steps\n", encoding="utf-8")
    _write_config(tmp_path, "refinement:\n  template: .smartai/templates/custom.md\n")
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(
        "## Functional Spec\n\n### 1. Steps\n\nOLD-CONTENT\n\nESTIMATED_SIZE: M\n"
    )

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)
    body = github.updated_bodies[-1]
    assert "## Functional Spec" in body
    assert SPEC_HEADING not in body

    github2 = FakeGitHubClient(_issue(body=body))
    llm2 = RecordingLLMClient(
        "## Functional Spec\n\n### 1. Steps\n\nNEW-CONTENT\n\nESTIMATED_SIZE: S\n"
    )

    run_refinement(5, repo_root=tmp_path, github_client=github2, llm_client=llm2)
    second = github2.updated_bodies[-1]
    assert second.count("## Functional Spec") == 1
    assert "OLD-CONTENT" not in second
    assert "NEW-CONTENT" in second


def test_configurable_goal_heading(tmp_path: Path) -> None:
    _write_config(tmp_path, 'refinement:\n  headings:\n    goal: "## Objective"\n')
    github = FakeGitHubClient(_issue(body="## Objective\n\nShip the feature.\n"))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)

    _, user_prompt = llm.calls[0]
    assert "Ship the feature." in user_prompt


def test_has_actionable_intent_accepts_concise_title() -> None:
    assert has_actionable_intent("Fix typo in README.md", "", []) is True


def test_has_actionable_intent_rejects_vague_title_and_empty_goal() -> None:
    assert has_actionable_intent("It's broken", "", []) is False


def test_has_actionable_intent_accepts_any_comment() -> None:
    assert has_actionable_intent("", "", [{"body": "anything"}]) is True


def test_run_refinement_empty_goal_routes_to_open_questions(tmp_path: Path) -> None:
    github = FakeGitHubClient(_issue(body="", title=""))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.aborted is False
    assert outcome.needs_clarification is True
    assert outcome.target_status == LABEL_NEEDS_HUMAN_REVIEW
    assert outcome.size_label is None
    # The deterministic guardrail skips the model entirely.
    assert llm.calls == []
    body = github.updated_bodies[-1]
    assert QUESTIONS_HEADING in body
    assert EMPTY_GOAL_QUESTIONS in body
    assert SPEC_HEADING not in body
    assert all(not label.startswith("size:") for label in github.added_labels)
    assert LABEL_NEEDS_REFINEMENT in github.removed_labels


def test_run_refinement_vague_title_routes_to_open_questions(tmp_path: Path) -> None:
    github = FakeGitHubClient(_issue(body="", title="It's broken"))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.needs_clarification is True
    assert outcome.target_status == LABEL_NEEDS_HUMAN_REVIEW
    assert llm.calls == []
    assert SPEC_HEADING not in github.updated_bodies[-1]


def test_run_refinement_actionable_title_with_empty_body_refines(
    tmp_path: Path,
) -> None:
    github = FakeGitHubClient(_issue(body="", title="Fix typo in README.md"))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.needs_clarification is False
    assert outcome.size_label == "size:M"
    assert len(llm.calls) == 1
    body = github.updated_bodies[-1]
    assert SPEC_HEADING in body
    assert QUESTIONS_HEADING not in body


def test_run_refinement_empty_goal_with_comment_refines(tmp_path: Path) -> None:
    github = FakeGitHubClient(
        _issue(body="", title=""),
        comments=[{"user": {"login": "alice"}, "body": "Please add caching."}],
    )
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.needs_clarification is False
    assert len(llm.calls) == 1
    assert SPEC_HEADING in github.updated_bodies[-1]


def test_run_refinement_respects_min_goal_chars_config(tmp_path: Path) -> None:
    _write_config(tmp_path, "refinement:\n  min_goal_chars: 1000\n")
    github = FakeGitHubClient(_issue(body=GOAL, title="Short title"))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    assert outcome.needs_clarification is True
    assert outcome.target_status == LABEL_NEEDS_HUMAN_REVIEW
    assert llm.calls == []


def test_run_refinement_guardrail_is_idempotent(tmp_path: Path) -> None:
    github = FakeGitHubClient(_issue(body="", title=""))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)
    first = github.updated_bodies[-1]
    assert first.count(QUESTIONS_HEADING) == 1

    # Re-running on the generated body stays on the guardrail (no tokens spent)
    # and replaces the block instead of duplicating it.
    github2 = FakeGitHubClient(_issue(body=first, title=""))
    llm2 = RecordingLLMClient(SPEC_RESPONSE)
    run_refinement(5, repo_root=tmp_path, github_client=github2, llm_client=llm2)

    second = github2.updated_bodies[-1]
    assert llm2.calls == []
    assert second.count(QUESTIONS_HEADING) == 1
    assert second.count(GENERATED_BLOCK_START) == 1


def test_system_prompt_forbids_guessing() -> None:
    prompt = build_system_prompt()

    assert "Never guess or invent a task" in prompt
    assert len(prompt.splitlines()) < 50


def test_build_system_prompt_substitutes_headings() -> None:
    headings = RefinementHeadings(
        goal="## Objective",
        spec="## Functional Spec",
        questions="## Questions",
    )

    prompt = build_system_prompt(headings)

    assert "## Functional Spec" in prompt
    assert "## Questions" in prompt
    assert "{spec}" not in prompt
    assert "{questions}" not in prompt


def test_run_refinement_uses_local_skill_override(tmp_path: Path) -> None:
    skills_dir = tmp_path / ".smartai" / "skills"
    skills_dir.mkdir(parents=True)
    (skills_dir / "refinement.md").write_text(
        "CUSTOM-SKILL-MARKER\n{spec}\n{questions}\n", encoding="utf-8"
    )
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)

    system_prompt, _ = llm.calls[0]
    assert "CUSTOM-SKILL-MARKER" in system_prompt
    assert SPEC_HEADING in system_prompt
    assert QUESTIONS_HEADING in system_prompt


@pytest.mark.parametrize("value", ['"1000"', "null", "-3", "0.5"])
def test_run_refinement_invalid_min_goal_chars_falls_back(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, value: str
) -> None:
    _write_config(tmp_path, f"refinement:\n  min_goal_chars: {value}\n")
    github = FakeGitHubClient(_issue(body=GOAL))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    with caplog.at_level(logging.WARNING):
        outcome = run_refinement(
            5, repo_root=tmp_path, github_client=github, llm_client=llm
        )

    # A malformed override never raises on the comparison; the default threshold
    # applies, so the actionable GOAL is refined instead of stranding the label.
    assert outcome.needs_clarification is False
    assert len(llm.calls) == 1
    assert "min_goal_chars" in caplog.text


def test_run_refinement_boolean_min_goal_chars_falls_back_to_default(
    tmp_path: Path,
) -> None:
    _write_config(tmp_path, "refinement:\n  min_goal_chars: false\n")
    github = FakeGitHubClient(_issue(body="", title=""))
    llm = RecordingLLMClient(SPEC_RESPONSE)

    outcome = run_refinement(
        5, repo_root=tmp_path, github_client=github, llm_client=llm
    )

    # `false` is not a valid threshold (a bare int would coerce it to 0 and
    # disable the guardrail); the default applies so the empty issue is guarded.
    assert outcome.needs_clarification is True
    assert llm.calls == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, MIN_GOAL_CHARS),
        (True, MIN_GOAL_CHARS),
        ("1000", MIN_GOAL_CHARS),
        (-1, MIN_GOAL_CHARS),
        (0.5, MIN_GOAL_CHARS),
        (7, 7),
        (0, 0),
    ],
)
def test_resolve_min_goal_chars_validates(value: Any, expected: int) -> None:
    assert _resolve_min_goal_chars({"min_goal_chars": value}) == expected


def test_resolve_min_goal_chars_defaults_when_absent() -> None:
    assert _resolve_min_goal_chars({}) == MIN_GOAL_CHARS


def test_run_refinement_wires_read_only_repo_tools(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)

    assert [tool["function"]["name"] for tool in llm.tools] == [
        "list_files",
        "read_file",
        "search_text",
    ]
    assert llm.tool_executor is not None
    # The executor is bound to repo_root, so the model can actually inspect it.
    assert llm.tool_executor("list_files", {}) == "src/mod.py"
    assert llm.tool_executor("read_file", {"path": "src/mod.py"}) == "x = 1"


def test_run_refinement_passes_default_max_tool_turns(tmp_path: Path) -> None:
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)

    assert llm.max_turns == [DEFAULT_MAX_TOOL_TURNS]


def test_run_refinement_respects_max_tool_turns_config(tmp_path: Path) -> None:
    _write_config(tmp_path, "refinement:\n  max_tool_turns: 3\n")
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    run_refinement(5, repo_root=tmp_path, github_client=github, llm_client=llm)

    assert llm.max_turns == [3]


def test_run_refinement_invalid_max_tool_turns_falls_back(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_config(tmp_path, "refinement:\n  max_tool_turns: 0\n")
    github = FakeGitHubClient(_issue())
    llm = RecordingLLMClient(SPEC_RESPONSE)

    with caplog.at_level(logging.WARNING):
        outcome = run_refinement(
            5, repo_root=tmp_path, github_client=github, llm_client=llm
        )

    assert llm.max_turns == [DEFAULT_MAX_TOOL_TURNS]
    assert "max_tool_turns" in caplog.text
    assert outcome.needs_clarification is False


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, DEFAULT_MAX_TOOL_TURNS),
        (True, DEFAULT_MAX_TOOL_TURNS),
        ("6", DEFAULT_MAX_TOOL_TURNS),
        (0, DEFAULT_MAX_TOOL_TURNS),
        (-1, DEFAULT_MAX_TOOL_TURNS),
        (2.5, DEFAULT_MAX_TOOL_TURNS),
        (1, 1),
        (9, 9),
    ],
)
def test_resolve_max_tool_turns_validates(value: Any, expected: int) -> None:
    assert _resolve_max_tool_turns({"max_tool_turns": value}) == expected


def test_resolve_max_tool_turns_defaults_when_absent() -> None:
    assert _resolve_max_tool_turns({}) == DEFAULT_MAX_TOOL_TURNS


def test_default_max_tool_turns_matches_bundled_config() -> None:
    bundled = load_bundled_defaults()["refinement"]

    assert bundled["max_tool_turns"] == DEFAULT_MAX_TOOL_TURNS


def test_system_prompt_instructs_read_only_inspection() -> None:
    prompt = build_system_prompt()

    assert "list_files" in prompt
    assert "read_file" in prompt
    assert "search_text" in prompt
    assert len(prompt.splitlines()) < 50
