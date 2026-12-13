"""Unit tests for :mod:`smart_ai.utils.repo_tools`."""

from __future__ import annotations

import multiprocessing
from pathlib import Path

import pytest

from smart_ai.utils import repo_tools
from smart_ai.utils.repo_tools import (
    MAX_LIST_ENTRIES,
    MAX_MATCH_CHARS,
    MAX_READ_CHARS,
    MAX_READ_LINES,
    MAX_SEARCH_CHARS,
    MAX_SEARCH_LINE_CHARS,
    MAX_SEARCH_MATCHES,
    REPO_TOOL_SCHEMAS,
    RepoToolError,
    _resolve_within_root,
    build_repo_tool_executor,
    list_files,
    read_file,
    search_text,
)


def _write(root: Path, relative: str, content: str) -> Path:
    """Create ``relative`` under ``root`` with ``content`` and return its path."""
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_list_files_lists_repository_files(tmp_path: Path) -> None:
    _write(tmp_path, "src/mod.py", "x = 1\n")
    _write(tmp_path, "README.md", "# hi\n")

    assert list_files(repo_root=tmp_path).splitlines() == ["README.md", "src/mod.py"]


def test_list_files_scopes_directory_and_pattern(tmp_path: Path) -> None:
    _write(tmp_path, "src/a.py", "")
    _write(tmp_path, "src/b.md", "")
    _write(tmp_path, "other/c.py", "")

    assert list_files("src", "*.py", repo_root=tmp_path).splitlines() == ["src/a.py"]


def test_list_files_skips_ignored_directories(tmp_path: Path) -> None:
    _write(tmp_path, "src/a.py", "")
    _write(tmp_path, ".git/HEAD", "")
    _write(tmp_path, "node_modules/pkg/index.js", "")

    result = list_files(repo_root=tmp_path)

    assert result.splitlines() == ["src/a.py"]


def test_list_files_caps_entries(tmp_path: Path) -> None:
    for index in range(MAX_LIST_ENTRIES + 5):
        _write(tmp_path, f"f{index:03d}.txt", "")

    lines = list_files(repo_root=tmp_path).splitlines()

    assert lines[-1] == f"... (truncated to {MAX_LIST_ENTRIES} entries)"
    assert len(lines) == MAX_LIST_ENTRIES + 1


def test_list_files_rejects_missing_directory(tmp_path: Path) -> None:
    assert list_files("nope", repo_root=tmp_path).startswith("Error:")


def test_list_files_reports_empty_directory(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()

    assert "No files found" in list_files("empty", repo_root=tmp_path)


def test_read_file_returns_requested_lines(tmp_path: Path) -> None:
    _write(tmp_path, "a.txt", "l1\nl2\nl3\nl4\n")

    assert read_file("a.txt", 2, 3, repo_root=tmp_path) == "l2\nl3"


def test_read_file_defaults_to_the_first_hunk(tmp_path: Path) -> None:
    _write(tmp_path, "a.txt", "l1\nl2\n")

    assert read_file("a.txt", repo_root=tmp_path) == "l1\nl2"


def test_read_file_caps_lines(tmp_path: Path) -> None:
    _write(tmp_path, "big.txt", "\n".join(f"l{i}" for i in range(500)) + "\n")

    result = read_file("big.txt", 1, 10_000, repo_root=tmp_path)
    body = result.split("\n... (truncated)")[0]

    assert result.endswith("... (truncated)")
    assert len(body.splitlines()) == MAX_READ_LINES
    assert body.splitlines()[0] == "l0"
    assert body.splitlines()[-1] == f"l{MAX_READ_LINES - 1}"


def test_read_file_caps_characters(tmp_path: Path) -> None:
    _write(tmp_path, "wide.txt", "x" * (MAX_READ_CHARS + 500))

    result = read_file("wide.txt", repo_root=tmp_path)

    assert result.endswith("... (truncated)")
    assert len(result.split("\n... (truncated)")[0]) == MAX_READ_CHARS


def test_read_file_rejects_parent_traversal(tmp_path: Path) -> None:
    assert "escapes the repository root" in read_file(
        "../secret.txt", repo_root=tmp_path
    )


def test_read_file_rejects_absolute_path(tmp_path: Path) -> None:
    assert read_file("/etc/passwd", repo_root=tmp_path).startswith("Error:")


def test_read_file_rejects_ignored_directory(tmp_path: Path) -> None:
    _write(tmp_path, ".git/config", "x")

    assert "ignored directory" in read_file(".git/config", repo_root=tmp_path)


def test_read_file_rejects_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (root / "link.txt").symlink_to(outside)

    assert "escapes the repository root" in read_file("link.txt", repo_root=root)


def test_read_file_reports_missing_file(tmp_path: Path) -> None:
    assert read_file("nope.txt", repo_root=tmp_path).startswith("Error:")


def test_read_file_rejects_invalid_range(tmp_path: Path) -> None:
    _write(tmp_path, "a.txt", "l1\n")

    assert read_file("a.txt", 3, 1, repo_root=tmp_path).startswith("Error:")


def test_resolve_within_root_raises_on_traversal(tmp_path: Path) -> None:
    with pytest.raises(RepoToolError):
        _resolve_within_root(tmp_path, "../escape")


def test_search_text_reports_path_line_and_content(tmp_path: Path) -> None:
    _write(tmp_path, "src/a.py", "import os\nVALUE = 1\n")
    _write(tmp_path, "src/b.py", "value = VALUE\n")

    assert search_text("VALUE", repo_root=tmp_path).splitlines() == [
        "src/a.py:2: VALUE = 1",
        "src/b.py:1: value = VALUE",
    ]


def test_search_text_supports_regex(tmp_path: Path) -> None:
    _write(tmp_path, "a.py", "foo(1)\nbar\n")

    assert search_text(r"foo\(\d+\)", repo_root=tmp_path).startswith("a.py:1: foo(1)")


def test_search_text_invalid_regex_falls_back_to_literal(tmp_path: Path) -> None:
    _write(tmp_path, "a.py", "a(b\n")

    assert "a.py:1: a(b" in search_text("a(b", repo_root=tmp_path)


def test_search_text_restricts_with_glob(tmp_path: Path) -> None:
    _write(tmp_path, "a.py", "needle\n")
    _write(tmp_path, "a.md", "needle\n")

    assert search_text("needle", glob="*.py", repo_root=tmp_path).splitlines() == [
        "a.py:1: needle"
    ]


def test_search_text_caps_matches(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "a.txt",
        "\n".join("needle" for _ in range(MAX_SEARCH_MATCHES + 10)) + "\n",
    )

    lines = search_text("needle", repo_root=tmp_path).splitlines()

    assert lines[-1] == f"... (truncated to {MAX_SEARCH_MATCHES} matches)"
    assert len(lines) == MAX_SEARCH_MATCHES + 1


def test_search_text_reports_no_matches(tmp_path: Path) -> None:
    _write(tmp_path, "a.txt", "hello\n")

    assert search_text("absent", repo_root=tmp_path) == "No matches found for 'absent'."


def test_search_text_skips_ignored_directories(tmp_path: Path) -> None:
    _write(tmp_path, ".git/x.txt", "needle\n")
    _write(tmp_path, "a.txt", "needle\n")

    assert search_text("needle", repo_root=tmp_path).splitlines() == ["a.txt:1: needle"]


def test_search_text_skips_undecodable_files(tmp_path: Path) -> None:
    (tmp_path / "bin.dat").write_bytes(b"\xff\xfe\x00")
    _write(tmp_path, "a.txt", "needle\n")

    assert search_text("needle", repo_root=tmp_path).splitlines() == ["a.txt:1: needle"]


def test_build_repo_tool_executor_dispatches_calls(tmp_path: Path) -> None:
    _write(tmp_path, "a.py", "needle\n")

    schemas, executor = build_repo_tool_executor(tmp_path)

    assert schemas is REPO_TOOL_SCHEMAS
    assert [schema["function"]["name"] for schema in schemas] == [
        "list_files",
        "read_file",
        "search_text",
    ]
    assert executor("list_files", {}) == "a.py"
    assert executor("read_file", {"path": "a.py"}) == "needle"
    assert executor("search_text", {"query": "needle"}) == "a.py:1: needle"


def test_build_repo_tool_executor_reports_invalid_calls(tmp_path: Path) -> None:
    _schemas, executor = build_repo_tool_executor(tmp_path)

    assert executor("unknown", {}).startswith("Error:")
    assert executor("read_file", {"bogus": 1}).startswith("Error:")
    assert executor("search_text", {}).startswith("Error:")


def test_list_files_skips_escaping_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    (root / "link.txt").symlink_to(outside)
    _write(root, "a.txt", "x")

    assert list_files(repo_root=root).splitlines() == ["a.txt"]


def test_list_files_keeps_internal_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    _write(root, "target.txt", "x")
    (root / "link.txt").symlink_to(root / "target.txt")

    assert list_files(repo_root=root).splitlines() == ["link.txt", "target.txt"]


def test_search_text_skips_escaping_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("needle\n", encoding="utf-8")
    (root / "link.txt").symlink_to(outside)
    _write(root, "a.txt", "needle\n")

    assert search_text("needle", repo_root=root).splitlines() == ["a.txt:1: needle"]


def test_search_text_truncates_oversized_lines(tmp_path: Path) -> None:
    _write(tmp_path, "min.js", "needle" + "x" * (MAX_MATCH_CHARS * 3) + "\n")

    lines = search_text("needle", repo_root=tmp_path).splitlines()

    assert lines[-1] == "... (truncated)"
    assert len(lines[0].split(": ", 1)[1]) == MAX_MATCH_CHARS


def test_search_text_caps_total_output(tmp_path: Path) -> None:
    body = "\n".join("needle" + "x" * 250 for _ in range(MAX_SEARCH_MATCHES)) + "\n"
    _write(tmp_path, "big.txt", body)

    result = search_text("needle", repo_root=tmp_path)

    assert result.endswith("... (truncated)")
    assert "(truncated to" not in result
    assert len(result) <= MAX_SEARCH_CHARS + len("\n... (truncated)") + 1


def test_search_text_matches_beyond_display_cap(tmp_path: Path) -> None:
    _write(tmp_path, "min.js", "x" * MAX_MATCH_CHARS + "needle\n")

    lines = search_text("needle", repo_root=tmp_path).splitlines()

    assert lines[0].startswith("min.js:1: ")
    assert lines[-1] == "... (truncated)"


def test_search_text_matches_end_anchored_patterns(tmp_path: Path) -> None:
    _write(tmp_path, "a.txt", "abcneedle\n")

    assert search_text("needle$", repo_root=tmp_path).startswith("a.txt:1: abcneedle")


def test_search_text_does_not_match_truncated_prefix(tmp_path: Path) -> None:
    _write(tmp_path, "a.txt", "x" * (MAX_MATCH_CHARS + 100) + "needle\n")

    assert search_text("x$", repo_root=tmp_path) == "No matches found for 'x$'."


def test_read_file_does_not_consume_lines_after_range(tmp_path: Path) -> None:
    _write(tmp_path, "a.txt", "first\n" + "x" * (MAX_READ_CHARS * 2) + "\n")

    assert read_file("a.txt", 1, 1, repo_root=tmp_path) == "first"


def test_build_repo_tool_executor_handles_malformed_paths(tmp_path: Path) -> None:
    _schemas, executor = build_repo_tool_executor(tmp_path)

    assert executor("read_file", {"path": "bad\x00name"}).startswith("Error:")
    assert executor("list_files", {"directory": "bad\x00dir"}).startswith("Error:")


def test_search_text_reports_incomplete_coverage(tmp_path: Path) -> None:
    _write(tmp_path, "min.js", "x" * (MAX_SEARCH_LINE_CHARS + 50) + "needle\n")

    result = search_text("needle", repo_root=tmp_path)

    assert "No matches found" in result
    assert "incomplete" in result


def test_search_text_aborts_on_regex_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not multiprocessing.get_all_start_methods():
        pytest.skip("no multiprocessing start method is available")
    monkeypatch.setattr(repo_tools, "SEARCH_TIMEOUT_SECONDS", 2.0)
    _write(tmp_path, "a.txt", "a" * 40 + "!\n")

    result = search_text(r"(a+)+$", repo_root=tmp_path)

    assert result.startswith("Error:")
    assert "aborted" in result


def test_search_text_reports_error_when_worker_fails_to_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Connection:
        def close(self) -> None:
            pass

    class _Process:
        def start(self) -> None:
            raise RuntimeError("cannot start")

    class _Context:
        def Pipe(
            self, *_args: object, **_kwargs: object
        ) -> tuple[_Connection, _Connection]:
            return _Connection(), _Connection()

        def Process(self, *_args: object, **_kwargs: object) -> _Process:
            return _Process()

    monkeypatch.setattr(repo_tools, "_process_context", _Context)
    _write(tmp_path, "a.txt", "needle\n")

    result = search_text("needle", repo_root=tmp_path)

    assert result.startswith("Error:")
    assert "worker" in result
