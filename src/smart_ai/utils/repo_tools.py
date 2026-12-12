"""Sandboxed, read-only repository inspection tools for Smart-AI.

The refinement workflow hands the LLM a bounded set of tools to inspect the
repository before drafting a specification. This module implements them:

* :func:`list_files` lists the non-ignored files under a directory;
* :func:`read_file` returns a slice of a single text file;
* :func:`search_text` reports deterministic regex/substring matches.

Sandboxing
----------
Every requested path is resolved with :meth:`pathlib.Path.resolve` relative to
``repo_root`` and strictly rejected when it escapes the root (via ``..`` or a
symlink) or enters :data:`IGNORED_DIRS` (including ``.git``). The tools never
write to disk, never run a shell command and never read outside ``repo_root``.

Only the Python standard library is used. :data:`REPO_TOOL_SCHEMAS` carries the
OpenAI-compatible declarations and :func:`build_repo_tool_executor` builds the
``(schemas, executor)`` pair consumed by the LLM tool-calling loop.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Directories never traversed nor read by the tools (generated or vendored).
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
#: Maximum number of entries returned by :func:`list_files`.
MAX_LIST_ENTRIES = 200
#: Maximum number of lines returned by a single :func:`read_file` call.
MAX_READ_LINES = 200
#: Maximum number of characters returned by a single :func:`read_file` call.
MAX_READ_CHARS = 12_000
#: Maximum number of matches returned by :func:`search_text`.
MAX_SEARCH_MATCHES = 50


class RepoToolError(ValueError):
    """Raised when a tool request escapes the sandbox or is otherwise invalid.

    The public tools catch this and return a human readable ``Error:`` string
    instead, so the model can recover without aborting the tool-calling loop.
    """


def _error(message: object) -> str:
    """Return a tool-facing error string for ``message``."""
    return f"Error: {message}"


def _resolve_within_root(repo_root: str | Path, relative: str) -> Path:
    """Resolve ``relative`` under ``repo_root`` and enforce the sandbox.

    Args:
        repo_root: Repository root the request must stay within.
        relative: Repository-relative path supplied by the model.

    Returns:
        The fully resolved absolute path.

    Raises:
        RepoToolError: If the resolved path escapes ``repo_root`` (including
            through a symlink) or enters an :data:`IGNORED_DIRS` directory.
    """
    root = Path(repo_root).resolve()
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        raise RepoToolError(f"path {relative!r} escapes the repository root.")
    inner = candidate.relative_to(root)
    if any(part in IGNORED_DIRS for part in inner.parts):
        raise RepoToolError(f"path {relative!r} is inside an ignored directory.")
    return candidate


def _matches_pattern(relative: str, name: str, pattern: str | None) -> bool:
    """Return ``True`` when ``pattern`` matches the path or its basename."""
    if not pattern:
        return True
    return fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(name, pattern)


def _iter_files(base: Path, root: Path, pattern: str | None) -> Iterator[str]:
    """Yield repository-relative POSIX paths of files under ``base``.

    Ignored directories are never traversed and ``pattern`` (when given) is
    matched against both the relative path and the basename.
    """
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS)
        for name in sorted(filenames):
            relative = (Path(dirpath) / name).relative_to(root).as_posix()
            if _matches_pattern(relative, name, pattern):
                yield relative


def list_files(
    directory: str = ".",
    pattern: str | None = None,
    repo_root: str | Path = ".",
) -> str:
    """List the non-ignored files under ``directory``.

    Args:
        directory: Repository-relative directory to scan (defaults to the root).
        pattern: Optional glob matched against the relative path or basename
            (for example ``*.py``).
        repo_root: Repository root the scan is sandboxed to.

    Returns:
        One repository-relative path per line, capped at :data:`MAX_LIST_ENTRIES`
        entries; an ``Error:`` string when the request is rejected.
    """
    try:
        base = _resolve_within_root(repo_root, directory)
    except RepoToolError as exc:
        return _error(exc)
    if not base.is_dir():
        return _error(RepoToolError(f"{directory!r} is not a directory."))

    root = Path(repo_root).resolve()
    entries = list(_iter_files(base, root, pattern))
    truncated = len(entries) > MAX_LIST_ENTRIES
    entries = entries[:MAX_LIST_ENTRIES]
    if not entries:
        suffix = f" matching {pattern!r}" if pattern else ""
        return f"No files found under {directory!r}{suffix}."
    if truncated:
        entries.append(f"... (truncated to {MAX_LIST_ENTRIES} entries)")
    return "\n".join(entries)


def read_file(
    path: str,
    start_line: int = 1,
    end_line: int = 200,
    repo_root: str | Path = ".",
) -> str:
    """Return an inclusive line slice of a sandboxed text file.

    Args:
        path: Repository-relative path of the file to read.
        start_line: First line to include (1-based).
        end_line: Last line to include (1-based, inclusive).
        repo_root: Repository root the read is sandboxed to.

    Returns:
        The requested lines, capped at :data:`MAX_READ_LINES` lines and
        :data:`MAX_READ_CHARS` characters; an ``Error:`` string when the
        request is rejected or the file cannot be read as UTF-8 text.
    """
    try:
        target = _resolve_within_root(repo_root, path)
    except RepoToolError as exc:
        return _error(exc)
    if not target.is_file():
        return _error(RepoToolError(f"{path!r} is not a readable file."))
    if start_line < 1 or end_line < start_line:
        return _error(RepoToolError(f"invalid line range {start_line}:{end_line}."))
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return _error(RepoToolError(f"{path!r} could not be read as text ({exc})."))

    last = min(end_line, start_line + MAX_READ_LINES - 1)
    selected = "\n".join(lines[start_line - 1 : last])
    truncated = end_line > last
    if len(selected) > MAX_READ_CHARS:
        selected = selected[:MAX_READ_CHARS]
        truncated = True
    if truncated:
        selected = f"{selected}\n... (truncated)"
    return selected


def search_text(
    query: str,
    glob: str | None = None,
    repo_root: str | Path = ".",
) -> str:
    """Search ``query`` across the sandboxed text files of the repository.

    Args:
        query: A regular expression; an invalid pattern falls back to a literal
            substring search so the model always gets deterministic results.
        glob: Optional glob restricting the files scanned (for example ``*.py``).
        repo_root: Repository root the search is sandboxed to.

    Returns:
        ``path:line: content`` lines capped at :data:`MAX_SEARCH_MATCHES`
        matches; an ``Error:`` string when the repository is missing.
    """
    try:
        regex = re.compile(query)
    except re.error:
        regex = re.compile(re.escape(query))

    root = Path(repo_root).resolve()
    if not root.is_dir():
        return _error(RepoToolError(f"{repo_root!r} is not a directory."))

    matches: list[str] = []
    for relative in _iter_files(root, root, glob):
        try:
            text = (root / relative).read_text(encoding="utf-8")
        except OSError, UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                matches.append(f"{relative}:{lineno}: {line.strip()}")
                if len(matches) > MAX_SEARCH_MATCHES:
                    break
        if len(matches) > MAX_SEARCH_MATCHES:
            break

    if not matches:
        return f"No matches found for {query!r}."
    truncated = len(matches) > MAX_SEARCH_MATCHES
    matches = matches[:MAX_SEARCH_MATCHES]
    if truncated:
        matches.append(f"... (truncated to {MAX_SEARCH_MATCHES} matches)")
    return "\n".join(matches)


#: OpenAI-compatible declarations of the read-only repository tools.
REPO_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List the non-ignored files of the repository under a directory "
                "(read-only)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": (
                            "Repository-relative directory to scan "
                            "(default: the repository root)."
                        ),
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Optional glob filter, e.g. '*.py'.",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range of a repository text file (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Repository-relative path to read.",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "First line to include (1-based).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Last line to include (1-based, inclusive).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": (
                "Search a regex or substring across the repository text files "
                "(read-only)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Regex (or substring) to look for.",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional glob filter, e.g. '*.py'.",
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def build_repo_tool_executor(
    repo_root: str | Path = ".",
) -> tuple[list[dict[str, Any]], Callable[[str, dict[str, Any]], str]]:
    """Return the tool ``(schemas, executor)`` pair bound to ``repo_root``.

    Args:
        repo_root: Repository root every dispatched call is sandboxed to.

    Returns:
        The :data:`REPO_TOOL_SCHEMAS` declarations and a dispatcher taking a
        ``(tool_name, arguments)`` pair and returning the tool output as a
        string. Invalid arguments and unknown tool names yield ``Error:``
        strings instead of raising, so the tool-calling loop keeps running.
    """
    root = Path(repo_root)

    def executor(tool_name: str, arguments: dict[str, Any]) -> str:
        """Dispatch one tool call to the matching sandboxed function."""
        params = arguments if isinstance(arguments, dict) else {}
        try:
            if tool_name == "list_files":
                return list_files(repo_root=root, **params)
            if tool_name == "read_file":
                return read_file(repo_root=root, **params)
            if tool_name == "search_text":
                return search_text(repo_root=root, **params)
        except TypeError as exc:
            return _error(f"invalid arguments for {tool_name!r}: {exc}")
        return _error(f"unknown tool {tool_name!r}.")

    return REPO_TOOL_SCHEMAS, executor
