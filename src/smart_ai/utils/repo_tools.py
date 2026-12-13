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
import multiprocessing
import os
import re
from collections.abc import Callable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any, TextIO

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
#: Maximum characters kept for the content of a single search match.
MAX_MATCH_CHARS = 400
#: Maximum characters returned across all matches by :func:`search_text`.
MAX_SEARCH_CHARS = 12_000
#: Maximum characters read from a single physical line during a search; longer
#: lines are skipped and reported as incomplete coverage rather than scanned.
MAX_SEARCH_LINE_CHARS = 10_000
#: Wall-clock seconds allowed for a single :func:`search_text` evaluation.
SEARCH_TIMEOUT_SECONDS = 10.0


class RepoToolError(ValueError):
    """Raised when a tool request escapes the sandbox or is otherwise invalid.

    The public tools catch this and return a human readable ``Error:`` string
    instead, so the model can recover without aborting the tool-calling loop.
    """


def _error(message: object) -> str:
    """Return a tool-facing error string for ``message``."""
    return f"Error: {message}"


def _sandbox_error(root: Path, resolved: Path) -> str | None:
    """Return the sandbox violation of ``resolved`` under ``root``, else ``None``."""
    if not resolved.is_relative_to(root):
        return "escapes the repository root"
    inner = resolved.relative_to(root)
    if any(part in IGNORED_DIRS for part in inner.parts):
        return "is inside an ignored directory"
    return None


def _resolve_within_root(repo_root: str | Path, relative: str) -> Path:
    """Resolve ``relative`` under ``repo_root`` and enforce the sandbox.

    Args:
        repo_root: Repository root the request must stay within.
        relative: Repository-relative path supplied by the model.

    Returns:
        The fully resolved absolute path.

    Raises:
        RepoToolError: If the resolved path escapes ``repo_root`` (including
            through a symlink), enters an :data:`IGNORED_DIRS` directory, or is
            not a valid filesystem path (for example an embedded NUL byte).
    """
    root = Path(repo_root).resolve()
    try:
        resolved = (root / relative).resolve()
    except (OSError, ValueError) as exc:
        raise RepoToolError(
            f"path {relative!r} is not a valid repository path ({exc})."
        ) from exc
    reason = _sandbox_error(root, resolved)
    if reason:
        raise RepoToolError(f"path {relative!r} {reason}.")
    return resolved


def _within_sandbox(root: Path, candidate: Path) -> bool:
    """Return ``True`` when ``candidate`` resolves inside ``root``'s sandbox.

    Resolving first rejects symlinks whose target escapes ``root`` or lands in
    an :data:`IGNORED_DIRS` directory, so traversal never yields a candidate
    that would expose external content. A candidate that cannot be resolved
    (invalid name) is rejected as well.
    """
    try:
        resolved = candidate.resolve()
    except OSError, ValueError:
        return False
    return _sandbox_error(root, resolved) is None


def _process_context() -> Any:
    """Return a multiprocessing context for the search worker.

    ``spawn`` is preferred because it starts a fresh, single-threaded
    interpreter, avoiding the deadlocks and deprecation that forking a
    multi-threaded parent entails; ``fork`` is only a last-resort fallback. The
    context is resolved lazily, so importing this module never starts a process.
    """
    methods = multiprocessing.get_all_start_methods()
    return multiprocessing.get_context("spawn" if "spawn" in methods else "fork")


def _search_worker(
    connection: Any, query: str, glob: str | None, repo_root: str | Path
) -> None:
    """Run :func:`_run_search` in a child process and send back its result."""
    try:
        connection.send(("ok", _run_search(query, glob, repo_root)))
    except Exception as exc:  # noqa: BLE001 - report any worker failure to the parent
        connection.send(("error", str(exc)))
    finally:
        connection.close()


def _search_with_timeout(
    query: str, glob: str | None, repo_root: str | Path, timeout: float
) -> str:
    """Run :func:`_run_search` in a killable worker bounded by ``timeout``.

    A catastrophic regex cannot be interrupted in-process, so the search runs in
    a child process that is terminated once ``timeout`` elapses. This keeps the
    parent's signal state untouched, unlike a process-global ``SIGALRM``. The
    untrusted regex is never run inline: if a worker cannot be started, a
    recoverable error is returned instead.

    Returns:
        The search output, or a recoverable ``Error:`` string on timeout or when
        the worker cannot be started.
    """
    context = _process_context()
    parent, child = context.Pipe(duplex=False)
    process = context.Process(
        target=_search_worker, args=(child, query, glob, repo_root), daemon=True
    )
    try:
        process.start()
    except OSError, RuntimeError:
        parent.close()
        child.close()
        return _error(
            RepoToolError(
                f"search for {query!r} could not be started in a worker process."
            )
        )
    child.close()
    try:
        if not parent.poll(timeout):
            process.terminate()
            return _error(
                RepoToolError(
                    f"search for {query!r} exceeded {timeout:g}s and was aborted."
                )
            )
        status, payload = parent.recv()
    except EOFError:
        return _error(RepoToolError(f"search for {query!r} was aborted."))
    finally:
        parent.close()
        if process.is_alive():
            process.terminate()
        process.join()
    if status == "error":
        return _error(RepoToolError(payload))
    return payload


def _matches_pattern(relative: str, name: str, pattern: str | None) -> bool:
    """Return ``True`` when ``pattern`` matches the path or its basename."""
    if not pattern:
        return True
    return fnmatch.fnmatch(relative, pattern) or fnmatch.fnmatch(name, pattern)


def _iter_files(base: Path, root: Path, pattern: str | None) -> Iterator[str]:
    """Yield repository-relative POSIX paths of sandboxed files under ``base``.

    Ignored directories are never traversed, every candidate is validated with
    :func:`_within_sandbox` (dropping symlinks that escape the sandbox), and
    ``pattern`` (when given) is matched against the path and the basename.
    """
    for dirpath, dirnames, filenames in os.walk(base):
        parent = Path(dirpath)
        dirnames[:] = sorted(
            name
            for name in dirnames
            if name not in IGNORED_DIRS and _within_sandbox(root, parent / name)
        )
        for name in sorted(filenames):
            candidate = parent / name
            relative = candidate.relative_to(root).as_posix()
            if not _matches_pattern(relative, name, pattern):
                continue
            if not _within_sandbox(root, candidate):
                continue
            yield relative


def _iter_lines(handle: TextIO, max_chars: int) -> Iterator[tuple[str, bool]]:
    """Yield ``(line, truncated)`` for each physical line of ``handle``.

    A line longer than ``max_chars`` characters is cut to ``max_chars`` and
    reported with ``truncated=True``; the rest of that physical line is then
    discarded without ever being held entirely in memory, so a minified asset
    cannot exhaust the runner.
    """
    while True:
        line = handle.readline(max_chars + 1)
        if line == "":
            return
        if line.endswith("\n"):
            yield line.rstrip("\r\n"), False
            continue
        if len(line) <= max_chars:
            yield line, False
            continue
        remainder = line[:max_chars]
        while line and not line.endswith("\n"):
            line = handle.readline(max_chars + 1)
        yield remainder, True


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
    entries = list(islice(_iter_files(base, root, pattern), MAX_LIST_ENTRIES + 1))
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
    last = min(end_line, start_line + MAX_READ_LINES - 1)
    truncated = end_line > last
    collected: list[str] = []
    chars = 0
    try:
        with target.open("r", encoding="utf-8") as handle:
            for lineno, (line, long_line) in enumerate(
                _iter_lines(handle, MAX_READ_CHARS), start=1
            ):
                if lineno < start_line:
                    continue
                if long_line:
                    truncated = True
                collected.append(line)
                chars += len(line) + 1
                if chars > MAX_READ_CHARS:
                    truncated = True
                    break
                if lineno >= last:
                    break
    except (OSError, UnicodeDecodeError) as exc:
        return _error(RepoToolError(f"{path!r} could not be read as text ({exc})."))

    selected = "\n".join(collected)
    if len(selected) > MAX_READ_CHARS:
        selected = selected[:MAX_READ_CHARS]
        truncated = True
    if truncated:
        selected = f"{selected}\n... (truncated)"
    return selected


def _run_search(
    query: str,
    glob: str | None,
    repo_root: str | Path,
) -> str:
    """Scan the sandboxed repository and render the ``path:line: content`` hits.

    Matching runs against the whole physical line; only the displayed content is
    capped at :data:`MAX_MATCH_CHARS`. Lines longer than
    :data:`MAX_SEARCH_LINE_CHARS` are skipped and reported as incomplete rather
    than matched as a truncated prefix. This core never installs process-global
    state; :func:`search_text` runs it inside a killable worker.
    """
    try:
        regex = re.compile(query)
    except re.error:
        regex = re.compile(re.escape(query))

    root = Path(repo_root).resolve()
    if not root.is_dir():
        return _error(RepoToolError(f"{repo_root!r} is not a directory."))

    matches: list[str] = []
    total_chars = 0
    display_truncated = False
    incomplete = False
    budget_exceeded = False
    for relative in _iter_files(root, root, glob):
        try:
            with (root / relative).open("r", encoding="utf-8") as handle:
                for lineno, (text, oversized_line) in enumerate(
                    _iter_lines(handle, MAX_SEARCH_LINE_CHARS), start=1
                ):
                    if oversized_line:
                        incomplete = True
                        continue
                    if not regex.search(text):
                        continue
                    content = text.strip()
                    if len(content) > MAX_MATCH_CHARS:
                        content = content[:MAX_MATCH_CHARS]
                        display_truncated = True
                    entry = f"{relative}:{lineno}: {content}"
                    if total_chars + len(entry) + 1 > MAX_SEARCH_CHARS:
                        budget_exceeded = True
                        break
                    matches.append(entry)
                    total_chars += len(entry) + 1
                    if len(matches) > MAX_SEARCH_MATCHES:
                        break
        except OSError, UnicodeDecodeError:
            continue
        if len(matches) > MAX_SEARCH_MATCHES or budget_exceeded:
            break

    if not matches:
        message = f"No matches found for {query!r}."
        if incomplete:
            message += (
                " Coverage was incomplete: lines longer than "
                f"{MAX_SEARCH_LINE_CHARS} characters were skipped."
            )
        return message
    if len(matches) > MAX_SEARCH_MATCHES:
        matches = matches[:MAX_SEARCH_MATCHES]
        matches.append(f"... (truncated to {MAX_SEARCH_MATCHES} matches)")
    elif budget_exceeded or display_truncated:
        matches.append("... (truncated)")
    if incomplete:
        matches.append(
            f"... (incomplete: lines longer than {MAX_SEARCH_LINE_CHARS} "
            "characters were skipped)"
        )
    return "\n".join(matches)


def search_text(
    query: str,
    glob: str | None = None,
    repo_root: str | Path = ".",
) -> str:
    """Search ``query`` across the sandboxed text files of the repository.

    The scan runs in a killable worker bounded by :data:`SEARCH_TIMEOUT_SECONDS`,
    so a catastrophic regex (for example ``(a+)+$``) cannot stall the workflow; a
    timeout yields a recoverable ``Error:`` string instead of hijacking the
    process-global signal state.

    Args:
        query: A regular expression; an invalid pattern falls back to a literal
            substring search so the model always gets deterministic results.
        glob: Optional glob restricting the files scanned (for example ``*.py``).
        repo_root: Repository root the search is sandboxed to.

    Returns:
        ``path:line: content`` lines capped at :data:`MAX_SEARCH_MATCHES`
        matches and :data:`MAX_SEARCH_CHARS` characters, with a truncation
        notice. Matching runs against the whole line; only the displayed content
        is capped at :data:`MAX_MATCH_CHARS`. Lines longer than
        :data:`MAX_SEARCH_LINE_CHARS` are skipped and reported as incomplete. An
        ``Error:`` string is returned when the repository is missing or the
        search times out.
    """
    return _search_with_timeout(query, glob, repo_root, SEARCH_TIMEOUT_SECONDS)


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
        except (TypeError, ValueError) as exc:
            return _error(f"invalid arguments for {tool_name!r}: {exc}")
        return _error(f"unknown tool {tool_name!r}.")

    return REPO_TOOL_SCHEMAS, executor
