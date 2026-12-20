"""Core refinement workflow for Smart-AI.

Triggered by the ``status:needs-refinement`` label, this workflow gathers
repository context and issue discussion, asks the configured LLM to produce a
specification section (or a clarification section when the issue is ambiguous),
upserts the generated section into the issue body, opportunistically
applies a ``size:*`` label, and drives the label-driven state machine towards
``status:needs-triage`` or ``status:needs-human-review``.

All deterministic logic (guarding, parsing, upsert, label transitions) lives in
plain Python; the LLM is only asked to reason about the specification itself.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from smart_ai.utils.config_loader import (
    load_bundled_skill,
    load_config,
    resolve_skill,
    resolve_template,
)
from smart_ai.utils.github_client import GitHubClient
from smart_ai.utils.llm_client import (
    DEFAULT_MAX_TOOL_TURNS,
    BaseLLMClient,
    get_llm_client,
)
from smart_ai.utils.repo_tools import build_repo_tool_executor

logger = logging.getLogger(__name__)

#: Label that triggers the refinement workflow and gates every execution.
LABEL_NEEDS_REFINEMENT = "status:needs-refinement"
#: State applied when human input is required (clarification or manual review).
LABEL_NEEDS_HUMAN_REVIEW = "status:needs-human-review"
#: State applied once the specification is ready for triage.
LABEL_NEEDS_TRIAGE = "status:needs-triage"
#: Prefix of the opportunistic effort label.
SIZE_LABEL_PREFIX = "size:"
#: Effort buckets the LLM is allowed to pick from.
VALID_SIZES: tuple[str, ...] = ("XS", "S", "M", "L", "XL", "XXL")

#: Minimum non-whitespace characters of intent (title + Goal) required before the
#: LLM is asked to draft a specification; overridable via ``refinement.min_goal_chars``.
MIN_GOAL_CHARS = 15

#: Fallback heading of the issue intent section; overridable via config.
GOAL_HEADING = "## Goal"
#: Fallback heading of the generated specification section. The resolved
#: template's first H2 heading takes precedence; this applies to free mode and to
#: templates that define no H2 heading.
SPEC_HEADING = "## Technical Specification"
#: Fallback heading of the generated clarification section; overridable via config.
QUESTIONS_HEADING = "## Open Questions"

#: Marker opening a generated block, so re-runs replace it whatever its heading.
GENERATED_BLOCK_START = "<!-- smart-ai:refinement:start -->"
#: Marker closing a generated block.
GENERATED_BLOCK_END = "<!-- smart-ai:refinement:end -->"

#: Matches the machine-readable size footer, tolerating surrounding backticks.
ESTIMATED_SIZE_RE = re.compile(
    r"^[ \t]*`?[ \t]*ESTIMATED_SIZE:[ \t]*(?P<size>[A-Za-z]+)[ \t]*`?[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)
#: Matches the machine-readable clarification footer.
NEEDS_CLARIFICATION_RE = re.compile(
    r"^[ \t]*`?[ \t]*NEEDS_CLARIFICATION:[ \t]*(?P<value>true|false)[ \t]*`?[ \t]*$",
    re.MULTILINE | re.IGNORECASE,
)
#: Matches any machine-readable footer line so it can be stripped from the body.
FOOTER_RE = re.compile(
    r"^[ \t]*`?[ \t]*(?:ESTIMATED_SIZE|NEEDS_CLARIFICATION):[^\n]*$",
    re.MULTILINE | re.IGNORECASE,
)
#: Matches an ATX heading (up to three leading spaces, optional closing hashes).
ATX_HEADING_RE = re.compile(r"^ {0,3}(?P<hashes>#{1,6})(?:[ \t]+(?P<text>.*?))?[ \t]*$")
#: Matches a trailing closing-hash run inside a heading's text.
CLOSING_HASHES_RE = re.compile(r"[ \t]+#+$")

#: Directories never listed in the repository context sent to the LLM.
IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "dist",
        "build",
    }
)
#: Upper bound on the number of tree entries included in the prompt.
MAX_TREE_ENTRIES = 400
#: Repository convention file included in the context when present.
AGENTS_FILE = "AGENTS.md"


class GitHubIssueClient(Protocol):
    """Subset of :class:`~smart_ai.utils.github_client.GitHubClient` used here."""

    def get_issue(self, issue_number: int) -> dict[str, Any]:
        """Return the raw payload of an issue."""
        ...

    def get_issue_comments(self, issue_number: int) -> list[dict[str, Any]]:
        """Return every comment of an issue."""
        ...

    def update_issue(
        self,
        issue_number: int,
        body: str | None = None,
        issue_type: str | None = None,
    ) -> dict[str, Any]:
        """Update the body and/or native type of an issue."""
        ...

    def add_label(self, issue_number: int, label: str) -> None:
        """Attach a label to an issue."""
        ...

    def remove_label(self, issue_number: int, label: str) -> None:
        """Detach a label from an issue."""
        ...


@dataclass(frozen=True)
class RefinementResult:
    """Parsed outcome of a single LLM refinement response.

    Attributes:
        section: The generated Markdown section, footers already stripped.
        needs_clarification: ``True`` when the model raised blocking questions.
        estimated_size: A validated effort bucket, or ``None`` when absent/invalid.
    """

    section: str
    needs_clarification: bool
    estimated_size: str | None


@dataclass(frozen=True)
class RefinementOutcome:
    """Summary of one :func:`run_refinement` execution.

    Attributes:
        aborted: ``True`` when the run stopped before mutating state (guardrail,
            empty response or concurrent edit).
        abort_reason: Human readable reason for the abort, when applicable.
        target_status: The ``status:*`` label applied, or ``None`` when aborted.
        size_label: The ``size:*`` label applied, or ``None``.
        needs_clarification: ``True`` when open questions were emitted.
    """

    aborted: bool
    abort_reason: str | None
    target_status: str | None
    size_label: str | None
    needs_clarification: bool


class EmptyRefinementError(ValueError):
    """Raised when a model response carries no specification or questions."""


@dataclass(frozen=True)
class RefinementHeadings:
    """Section headings used to locate and produce issue sections.

    Attributes:
        goal: Heading of the issue intent section (an input convention).
        spec: Heading of the generated specification section.
        questions: Heading of the generated clarification section.
    """

    goal: str = GOAL_HEADING
    spec: str = SPEC_HEADING
    questions: str = QUESTIONS_HEADING


#: Headings used when the caller does not resolve them from template/config.
DEFAULT_HEADINGS = RefinementHeadings()

#: Clarification emitted when the issue states no actionable goal, so the author
#: is asked to describe the expected behaviour instead of a spec being invented.
EMPTY_GOAL_QUESTIONS = (
    "The issue does not describe an actionable goal yet, so no specification "
    "could be drafted. Please clarify:\n\n"
    "- What behaviour should change, and why?\n"
    "- Which part of the repository is affected?\n"
    "- How should the change be verified?\n\n"
    "Then re-apply the `status:needs-refinement` label."
)


def _meaningful_char_count(text: str) -> int:
    """Return the number of non-whitespace characters in ``text``."""
    return len(re.sub(r"\s+", "", text))


def has_actionable_intent(
    title: str,
    goal: str,
    comments: Sequence[dict[str, Any]],
    minimum: int = MIN_GOAL_CHARS,
) -> bool:
    """Return ``True`` when the issue carries enough intent to refine.

    Any comment counts as human engagement, so the issue is refined. Otherwise the
    title and Goal must together carry at least ``minimum`` non-whitespace
    characters: a concise, self-contained title (e.g. ``Fix typo in README.md``)
    is enough, while an empty or vague issue is not.
    """
    if comments:
        return True
    return _meaningful_char_count(f"{title}\n{goal}") >= minimum


def _resolve_min_goal_chars(refinement_config: dict[str, Any]) -> int:
    """Return a validated ``refinement.min_goal_chars`` threshold.

    Falls back to :data:`MIN_GOAL_CHARS` when the configured value is missing or
    is not a plain non-negative integer (a string, ``null``, boolean or float).
    This keeps a malformed override from raising on the integer comparison and
    stranding the issue on its trigger label.
    """
    if "min_goal_chars" not in refinement_config:
        return MIN_GOAL_CHARS
    value = refinement_config["min_goal_chars"]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        logger.warning(
            "Ignoring invalid refinement.min_goal_chars=%r; using the default %d.",
            value,
            MIN_GOAL_CHARS,
        )
        return MIN_GOAL_CHARS
    return value


def _resolve_max_tool_turns(refinement_config: dict[str, Any]) -> int:
    """Return a validated ``refinement.max_tool_turns`` bound.

    Falls back to :data:`~smart_ai.utils.llm_client.DEFAULT_MAX_TOOL_TURNS` when
    the configured value is missing or is not a strictly positive integer (a
    string, ``null``, boolean, float, zero or negative). This keeps a malformed
    override from disabling the bounded tool loop, capping it at zero turns, or
    raising while the loop is wired.
    """
    if "max_tool_turns" not in refinement_config:
        return DEFAULT_MAX_TOOL_TURNS
    value = refinement_config["max_tool_turns"]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        logger.warning(
            "Ignoring invalid refinement.max_tool_turns=%r; using the default %d.",
            value,
            DEFAULT_MAX_TOOL_TURNS,
        )
        return DEFAULT_MAX_TOOL_TURNS
    return value


def _build_open_questions(headings: RefinementHeadings) -> str:
    """Return a standard ``## Open Questions`` section asking for the goal."""
    return f"{headings.questions}\n\n{EMPTY_GOAL_QUESTIONS}"


def _heading_title(line: str) -> str | None:
    """Return the normalized title of an H2 heading line, else ``None``.

    Tolerates up to three leading spaces and an optional closing hash run, so
    ``   ## Notes ##`` normalizes to ``## Notes``. Non-H2 lines yield ``None``.
    """
    match = ATX_HEADING_RE.match(line)
    if match is None or match.group("hashes") != "##":
        return None
    text = (match.group("text") or "").strip()
    text = CLOSING_HASHES_RE.sub("", text).strip()
    return f"## {text}".rstrip()


def _iter_lines_with_headings(body: str) -> Iterator[tuple[str, str | None, bool]]:
    """Yield ``(line, heading, fenced)`` with fence-aware H2 detection.

    ``heading`` is the stripped H2 title when ``line`` is a real ``## `` heading
    outside a fenced code block, and ``None`` otherwise. ``fenced`` is ``True``
    for lines inside (or delimiting) a fenced code block. Fences open with a run
    of three or more backticks or tildes and close with a run of the same
    character.
    """
    fence_char: str | None = None
    fence_len = 0
    for line in body.splitlines():
        stripped = line.strip()
        if fence_char is not None:
            if (
                stripped
                and set(stripped) == {fence_char}
                and len(stripped) >= fence_len
            ):
                fence_char = None
            yield line, None, True
            continue
        if stripped[:3] in {"```", "~~~"}:
            fence_char = stripped[0]
            fence_len = len(stripped) - len(stripped.lstrip(fence_char))
            yield line, None, True
            continue
        yield line, _heading_title(line), False


def _collect_section(body: str, heading: str) -> list[str]:
    """Return the raw lines of the first ``heading`` section, fence-aware."""
    collected: list[str] = []
    collecting = False
    for line, found, _fenced in _iter_lines_with_headings(body):
        if found is not None:
            if collecting:
                break
            collecting = found == heading
            continue
        if collecting:
            collected.append(line)
    return collected


def _first_heading(text: str) -> str | None:
    """Return the first unfenced H2 heading of ``text``, or ``None``."""
    for _line, heading, _fenced in _iter_lines_with_headings(text):
        if heading is not None:
            return heading
    return None


def resolve_headings(
    config: dict[str, Any] | None = None,
    template: str | None = None,
) -> RefinementHeadings:
    """Resolve the section headings from configuration and the template.

    ``goal`` and ``questions`` come from ``refinement.headings`` (falling back to
    the bundled defaults). ``spec`` is the template's first H2 heading when a
    template is available, otherwise the configured/default specification heading.
    """
    overrides = ((config or {}).get("refinement") or {}).get("headings") or {}
    spec = overrides.get("spec") or SPEC_HEADING
    if template:
        spec = _first_heading(template) or spec
    return RefinementHeadings(
        goal=overrides.get("goal") or GOAL_HEADING,
        spec=spec,
        questions=overrides.get("questions") or QUESTIONS_HEADING,
    )


def extract_goal(body: str, heading: str = GOAL_HEADING) -> str:
    """Return the text of the ``heading`` section, or ``""`` when absent."""
    collected = _collect_section(body, heading)
    while collected and collected[-1].strip() in {"", "---"}:
        collected.pop()
    return "\n".join(collected).strip()


def extract_section(body: str, heading: str) -> str:
    """Return the text of an H2 ``heading`` section, or ``""`` when absent."""
    return "\n".join(_collect_section(body, heading)).strip()


def _strip_marked_blocks(lines: Sequence[str]) -> tuple[list[str], bool]:
    """Remove complete, unfenced generated blocks and report marker presence.

    Preserve unmatched markers and their content. Report unmatched markers too
    so the caller does not apply legacy heading removal to damaged blocks.
    """
    kept: list[str] = []
    pending: list[str] | None = None
    found = False
    for line, _heading, fenced in _iter_lines_with_headings("\n".join(lines)):
        stripped = line.strip()
        if not fenced and stripped == GENERATED_BLOCK_START:
            found = True
            if pending is not None:
                kept.extend(pending)
            pending = [line]
        elif not fenced and stripped == GENERATED_BLOCK_END:
            found = True
            if pending is None:
                kept.append(line)
            else:
                pending = None
        elif pending is not None:
            pending.append(line)
        else:
            kept.append(line)
    if pending is not None:
        kept.extend(pending)
    return kept, found


def strip_generated_sections(
    body: str, headings: RefinementHeadings = DEFAULT_HEADINGS
) -> str:
    """Return ``body`` without any previously generated specification/questions.

    Marker-delimited blocks are removed first; when the body carries no marker,
    the legacy heading-based removal is used so pre-marker bodies still upgrade
    cleanly. Only whole ``## `` (H2) sections outside fenced code are dropped.
    """
    kept, found_marker = _strip_marked_blocks(body.splitlines())
    if found_marker:
        return "\n".join(kept).rstrip()

    generated = {headings.spec, headings.questions}
    kept = []
    skipping = False
    for line, heading, _fenced in _iter_lines_with_headings(body):
        if heading is not None:
            skipping = heading in generated
        if not skipping:
            kept.append(line)
    return "\n".join(kept).rstrip()


def _has_heading(text: str, heading: str) -> bool:
    """Return ``True`` when ``text`` contains ``heading`` as an unfenced H2."""
    return any(
        found == heading for _line, found, _fenced in _iter_lines_with_headings(text)
    )


def _footer_indices(text: str) -> set[int]:
    """Return indices of the trailing, unfenced machine-readable footer lines.

    Only the final run of footer lines (blank lines allowed in between) is
    considered, so fenced examples or mid-document samples are preserved.
    """
    lines = text.splitlines()
    fenced = [flag for _line, _heading, flag in _iter_lines_with_headings(text)]
    indices: set[int] = set()
    for index in range(len(lines) - 1, -1, -1):
        if not lines[index].strip():
            continue
        if fenced[index] or not FOOTER_RE.match(lines[index]):
            break
        indices.add(index)
    return indices


def _first_match(
    pattern: re.Pattern[str], lines: Sequence[str]
) -> re.Match[str] | None:
    """Return the first match of ``pattern`` across ``lines``, if any."""
    for line in lines:
        match = pattern.match(line)
        if match:
            return match
    return None


def _ensure_heading(text: str, heading: str) -> str:
    """Guarantee ``text`` opens with ``heading``, replacing any other H2 title."""
    stripped = text.strip()
    if not stripped:
        return heading
    lines = stripped.splitlines()
    if _heading_title(lines[0]) is not None:
        remainder = "\n".join(lines[1:]).strip()
        return f"{heading}\n\n{remainder}" if remainder else heading
    return f"{heading}\n\n{stripped}"


def _demote_inner_headings(text: str) -> str:
    """Demote any ``## `` heading after the first line to ``### ``.

    Keeps a generated block a single H2 section so re-runs can replace it
    wholesale, even when free/custom templates emit extra top-level headings.
    """
    lines = text.splitlines()
    if len(lines) <= 1:
        return text
    demoted = [lines[0]]
    for line, heading, _fenced in _iter_lines_with_headings("\n".join(lines[1:])):
        if heading is not None:
            demoted.append(re.sub(r"^( {0,3}##)", r"\1#", line, count=1))
        else:
            demoted.append(line)
    return "\n".join(demoted)


def _section_has_content(section: str) -> bool:
    """Return ``True`` when ``section`` has content beyond its heading line."""
    lines = section.splitlines()
    return bool("\n".join(lines[1:]).strip())


def parse_refinement_response(
    text: str,
    *,
    spec_heading: str = SPEC_HEADING,
    questions_heading: str = QUESTIONS_HEADING,
) -> RefinementResult:
    """Parse a raw LLM response into a :class:`RefinementResult`.

    Extracts and strips the trailing ``ESTIMATED_SIZE`` / ``NEEDS_CLARIFICATION``
    footers, ignoring fenced examples. Keeps only a valid effort bucket and
    normalises the leading heading. A response carrying the clarification heading
    is treated as a clarification request, even without the footer.
    """
    lines = text.splitlines()
    footer_indices = _footer_indices(text)
    footer_lines = [lines[index] for index in sorted(footer_indices)]

    clarification_match = _first_match(NEEDS_CLARIFICATION_RE, footer_lines)
    needs_clarification = bool(
        clarification_match and clarification_match.group("value").lower() == "true"
    ) or _has_heading(text, questions_heading)

    size_match = _first_match(ESTIMATED_SIZE_RE, footer_lines)
    estimated_size: str | None = None
    if size_match:
        candidate = size_match.group("size").upper()
        if candidate in VALID_SIZES:
            estimated_size = candidate

    body = "\n".join(
        line for index, line in enumerate(lines) if index not in footer_indices
    ).strip()
    heading = questions_heading if needs_clarification else spec_heading
    section = _demote_inner_headings(_ensure_heading(body, heading))
    if not _section_has_content(section):
        raise EmptyRefinementError(
            "Refinement response contains no specification or questions content."
        )
    return RefinementResult(
        section=section,
        needs_clarification=needs_clarification,
        estimated_size=estimated_size,
    )


#: Skill (and bundled asset stem) supplying the refinement system prompt.
SKILL_REFINEMENT = "refinement"


def build_system_prompt(
    headings: RefinementHeadings = DEFAULT_HEADINGS,
    skill: str | None = None,
) -> str:
    """Return the refinement system prompt rendered from the skill asset.

    Args:
        headings: Section headings substituted into the ``{spec}`` and
            ``{questions}`` placeholders.
        skill: Skill Markdown to render; falls back to the bundled
            ``refinement`` skill when omitted.

    Returns:
        The system prompt with both placeholders replaced by resolved headings.
    """
    template = skill if skill is not None else load_bundled_skill(SKILL_REFINEMENT)
    return re.sub(
        r"\{(spec|questions)\}",
        lambda match: getattr(headings, match.group(1)),
        template,
    )


def _format_comments(comments: Sequence[dict[str, Any]]) -> str:
    """Render issue comments as a compact ``@author: body`` transcript."""
    if not comments:
        return "(no comments)"
    rendered: list[str] = []
    for comment in comments:
        user = comment.get("user") or {}
        author = user.get("login", "unknown")
        body = (comment.get("body") or "").strip()
        rendered.append(f"@{author}: {body}")
    return "\n\n".join(rendered)


def build_user_prompt(
    *,
    goal: str,
    comments: Sequence[dict[str, Any]],
    context: str,
    template: str | None,
    title: str = "",
    previous_questions: str = "",
    spec_heading: str = SPEC_HEADING,
) -> str:
    """Assemble the user prompt from context, goal, discussion and template.

    Args:
        goal: The issue's ``## Goal`` text (or the whole body as a fallback).
        comments: Raw issue comment payloads.
        context: Repository context produced by :func:`gather_repository_context`.
        template: Template Markdown to follow, or ``None`` for free structuring.
        title: The issue title, which may carry the request when the body is empty.
        previous_questions: Existing ``## Open Questions`` awaiting human answers.
        spec_heading: Heading the free-mode specification section must start with.
    """
    parts = [
        "# Repository context",
        context,
        "",
        "# Issue Title",
        title or "(no title)",
        "",
        "# Issue Goal",
        goal or "(no Goal section found)",
    ]
    if previous_questions:
        parts += [
            "",
            "# Previous open questions",
            (
                "This issue is being re-refined; the questions below were already "
                "asked and may be answered in the discussion:"
            ),
            "",
            previous_questions,
        ]
    parts += [
        "",
        "# Discussion",
        _format_comments(comments),
        "",
        "# Output format",
    ]
    if template is None:
        parts.append(
            "No template is imposed: structure the specification freely while "
            f"keeping the `{spec_heading}` heading and the required footer."
        )
    else:
        parts.append("Follow this structure exactly, keeping the section headings:")
        parts.append("")
        parts.append(template)
    parts += ["", "# Task", "Produce the refinement output now."]
    return "\n".join(parts)


def gather_repository_context(repo_root: str | Path = ".") -> str:
    """Return a capped file tree plus ``AGENTS.md`` for the prompt.

    Heavy or generated directories are skipped so the context stays small and
    deterministic. The tree is truncated at :data:`MAX_TREE_ENTRIES` entries.
    """
    root = Path(repo_root)
    files: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for name in sorted(filenames):
            files.append(os.path.relpath(os.path.join(dirpath, name), root))
            if len(files) >= MAX_TREE_ENTRIES:
                break
        if len(files) >= MAX_TREE_ENTRIES:
            break

    lines = ["### File tree", *files]
    if len(files) >= MAX_TREE_ENTRIES:
        lines.append(f"... (truncated to {MAX_TREE_ENTRIES} entries)")

    agents_path = root / AGENTS_FILE
    if agents_path.is_file():
        lines += ["", "### AGENTS.md", agents_path.read_text(encoding="utf-8").strip()]
    return "\n".join(lines)


def _wrap_generated_block(section: str) -> str:
    """Wrap ``section`` between the generated-block markers."""
    return f"{GENERATED_BLOCK_START}\n{section}\n{GENERATED_BLOCK_END}"


def _upsert_body(
    body: str, section: str, headings: RefinementHeadings = DEFAULT_HEADINGS
) -> str:
    """Append ``section`` to ``body`` after removing previously generated blocks."""
    base = strip_generated_sections(body, headings)
    block = _wrap_generated_block(section)
    return f"{base}\n\n{block}" if base else block


def _issue_labels(issue: dict[str, Any]) -> set[str]:
    """Return the set of label names carried by an issue payload."""
    return {
        label["name"]
        for label in issue.get("labels", [])
        if isinstance(label, dict) and label.get("name")
    }


def _aborted(reason: str) -> RefinementOutcome:
    """Return an outcome describing a run that stopped without mutating state."""
    return RefinementOutcome(
        aborted=True,
        abort_reason=reason,
        target_status=None,
        size_label=None,
        needs_clarification=False,
    )


def run_refinement(
    issue_number: int,
    *,
    repo_root: str | Path = ".",
    github_client: GitHubIssueClient | None = None,
    llm_client: BaseLLMClient | None = None,
) -> RefinementOutcome:
    """Run the refinement workflow for ``issue_number``.

    Aborts without side effects when the ``status:needs-refinement`` label is
    absent. Otherwise upserts the generated section, replaces the ``size:*``
    label when a valid size is produced, and applies the next ``status:*`` label.

    Args:
        issue_number: The repository issue number to refine.
        repo_root: Repository root used for config, template and context.
        github_client: Injected client (tests); built from the environment when
            omitted.
        llm_client: Injected client (tests); resolved from config when omitted.

    Returns:
        A :class:`RefinementOutcome` describing the actions performed.
    """
    github = github_client or GitHubClient()
    issue = github.get_issue(issue_number)
    labels = _issue_labels(issue)
    if LABEL_NEEDS_REFINEMENT not in labels:
        reason = (
            f"issue #{issue_number} is not labelled {LABEL_NEEDS_REFINEMENT!r}; "
            "refinement aborted."
        )
        logger.warning(reason)
        return _aborted(reason)

    config = load_config(repo_root)
    refinement_config = config.get("refinement") or {}
    auto_approve = refinement_config.get("auto_approve", False) is True
    llm_config = config.get("llm") or {}
    template = resolve_template(config, repo_root)
    headings = resolve_headings(config, template)

    title = issue.get("title") or ""
    body = issue.get("body") or ""
    # Fall back to the whole body (minus any generated block) when the issue
    # carries no `## Goal` section, so a re-run after the guardrail stays empty.
    if _has_heading(body, headings.goal):
        goal = extract_goal(body, headings.goal)
    else:
        goal = strip_generated_sections(body, headings).strip()
    previous_questions = extract_section(body, headings.questions)
    comments = github.get_issue_comments(issue_number)

    min_goal_chars = _resolve_min_goal_chars(refinement_config)
    if has_actionable_intent(title, goal, comments, min_goal_chars):
        llm = llm_client or get_llm_client(llm_config)
        max_tool_turns = _resolve_max_tool_turns(refinement_config)
        logger.info(
            "Refining issue #%s (model=%s, template=%s, max_tool_turns=%d).",
            issue_number,
            llm_config.get("model"),
            refinement_config.get("template", "default"),
            max_tool_turns,
        )
        tools, tool_executor = build_repo_tool_executor(repo_root)
        response = llm.generate_with_tools(
            build_system_prompt(headings, resolve_skill(SKILL_REFINEMENT, repo_root)),
            build_user_prompt(
                goal=goal,
                comments=comments,
                context=gather_repository_context(repo_root),
                template=template,
                title=title,
                previous_questions=previous_questions,
                spec_heading=headings.spec,
            ),
            tools,
            tool_executor,
            max_turns=max_tool_turns,
        )
        try:
            result = parse_refinement_response(
                response,
                spec_heading=headings.spec,
                questions_heading=headings.questions,
            )
        except EmptyRefinementError as exc:
            reason = f"empty refinement response for issue #{issue_number}: {exc}"
            logger.warning(reason)
            return _aborted(reason)
    else:
        # Deterministic guardrail: never spend tokens (nor let the model invent a
        # task) on an issue that carries no actionable intent. Emit the standard
        # clarification and let the shared mutation path route it to review.
        logger.info(
            "Issue #%s states no actionable goal; skipping the LLM and asking "
            "the author to clarify.",
            issue_number,
        )
        result = RefinementResult(
            section=_build_open_questions(headings),
            needs_clarification=True,
            estimated_size=None,
        )

    if (github.get_issue(issue_number).get("body") or "") != body:
        reason = (
            f"issue #{issue_number} body changed during refinement; aborting to "
            "avoid overwriting concurrent edits."
        )
        logger.warning(reason)
        return _aborted(reason)

    github.update_issue(issue_number, body=_upsert_body(body, result.section, headings))
    logger.info(
        "Updated issue #%s body with %s.",
        issue_number,
        "open questions" if result.needs_clarification else "a technical specification",
    )

    size_label: str | None = None
    if result.estimated_size is not None:
        stale = sorted(label for label in labels if label.startswith(SIZE_LABEL_PREFIX))
        for existing in stale:
            github.remove_label(issue_number, existing)
        size_label = f"{SIZE_LABEL_PREFIX}{result.estimated_size}"
        github.add_label(issue_number, size_label)
        logger.info("Applied size label %r to issue #%s.", size_label, issue_number)
    else:
        logger.warning(
            "No valid ESTIMATED_SIZE for issue #%s; skipping the size label.",
            issue_number,
        )

    if result.needs_clarification or not auto_approve:
        target_status = LABEL_NEEDS_HUMAN_REVIEW
    else:
        target_status = LABEL_NEEDS_TRIAGE
    # Clear the obsolete destination state so only the selected one remains.
    for obsolete in (LABEL_NEEDS_HUMAN_REVIEW, LABEL_NEEDS_TRIAGE):
        if obsolete != target_status and obsolete in labels:
            github.remove_label(issue_number, obsolete)
    # Attach the destination before dropping the trigger so a failure here can be
    # retried without the guardrail aborting the next run.
    github.add_label(issue_number, target_status)
    github.remove_label(issue_number, LABEL_NEEDS_REFINEMENT)
    logger.info("Transitioned issue #%s to %r.", issue_number, target_status)

    return RefinementOutcome(
        aborted=False,
        abort_reason=None,
        target_status=target_status,
        size_label=size_label,
        needs_clarification=result.needs_clarification,
    )


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse CLI arguments, falling back to ``ISSUE_NUMBER`` for the issue."""
    parser = argparse.ArgumentParser(
        prog="smart-ai-refinement",
        description="Run the Smart-AI refinement workflow for a GitHub issue.",
    )
    parser.add_argument("--issue-number", type=int, help="Issue number to refine.")
    parser.add_argument(
        "--repo-root",
        default=".",
        help="Repository root holding .smartai/ (default: current directory).",
    )
    parser.add_argument(
        "--repository",
        default=None,
        help="Target repository as owner/repo (default: GITHUB_REPOSITORY).",
    )
    args = parser.parse_args(argv)
    if args.issue_number is None:
        env_value = os.environ.get("ISSUE_NUMBER")
        if not env_value:
            parser.error(
                "--issue-number is required (or set the ISSUE_NUMBER environment variable)."
            )
        args.issue_number = int(env_value)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint running the refinement workflow.

    Returns:
        ``0`` on completion, including a clean guardrail abort.
    """
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s: %(message)s"
    )
    args = _parse_args(argv)
    github = GitHubClient(repository=args.repository) if args.repository else None
    outcome = run_refinement(
        args.issue_number,
        repo_root=args.repo_root,
        github_client=github,
    )
    if outcome.aborted:
        logger.warning("Refinement did not run: %s", outcome.abort_reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
