"""Unit tests for :mod:`smart_ai.utils.github_client`."""

from __future__ import annotations

import json
import urllib.parse
from typing import Any, cast

import pytest
import responses as responses_lib
from github import GithubException, GithubRetry

from smart_ai.utils import github_client as github_client_module
from smart_ai.utils.github_client import GitHubClient, GitHubClientError

REPO = "octo/demo"
TOKEN = "test-token"
# PyGithub always serialises the default HTTPS port (443) in request URLs.
REPO_URL = f"https://api.github.com:443/repos/{REPO}"


def _register_repo() -> None:
    """Register the repository GET performed by ``GitHubClient`` at build time."""
    responses_lib.add(responses_lib.GET, REPO_URL, json={"full_name": REPO})


def _client() -> GitHubClient:
    return GitHubClient(token=TOKEN, repository=REPO)


def _request_body(call: Any) -> Any:
    """Return the JSON-decoded request body of a ``responses`` call."""
    return json.loads(cast(bytes, call.request.body))


def test_missing_token_and_repository_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # GitHub Actions exports GITHUB_TOKEN/GITHUB_REPOSITORY: clear them so the
    # missing-configuration branch is exercised instead of hitting the API.
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_REPOSITORY", raising=False)

    with pytest.raises(GitHubClientError):
        GitHubClient(token="", repository=REPO)
    with pytest.raises(GitHubClientError):
        GitHubClient(token=TOKEN, repository="")


def test_build_github_configures_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class _FakeGithub:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def get_repo(self, name: str) -> object:
            captured["repo"] = name
            return object()

    monkeypatch.setattr(github_client_module, "Github", _FakeGithub)
    GitHubClient(token=TOKEN, repository=REPO)

    retry = captured["retry"]
    # A GithubRetry keeps PyGithub's GitHub-aware policy; a bare int would not.
    assert isinstance(retry, GithubRetry)
    assert retry.total == 3
    assert captured["repo"] == REPO


def test_repository_lookup_failure_is_wrapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingGithub:
        def __init__(self, **kwargs: object) -> None:
            pass

        def get_repo(self, name: str) -> object:
            raise GithubException(401, {"message": "Bad credentials"}, None)

    monkeypatch.setattr(github_client_module, "Github", _FailingGithub)

    with pytest.raises(GitHubClientError) as exc_info:
        GitHubClient(token=TOKEN, repository=REPO)

    assert exc_info.value.status_code == 401


@responses_lib.activate
def test_get_issue_returns_raw_payload() -> None:
    _register_repo()
    responses_lib.add(
        responses_lib.GET,
        f"{REPO_URL}/issues/4",
        json={"id": 987654, "number": 4, "type": {"name": "Task"}, "body": "hi"},
    )

    issue = _client().get_issue(4)

    assert issue["id"] == 987654
    assert issue["type"]["name"] == "Task"


@responses_lib.activate
def test_get_issue_comments_returns_raw_payloads() -> None:
    _register_repo()
    responses_lib.add(
        responses_lib.GET,
        f"{REPO_URL}/issues/4/comments",
        json=[{"id": 1, "body": "hello"}, {"id": 2, "body": "world"}],
    )

    comments = _client().get_issue_comments(4)

    assert [comment["body"] for comment in comments] == ["hello", "world"]


@responses_lib.activate
def test_update_issue_writes_body_and_native_type() -> None:
    _register_repo()
    patch = responses_lib.add(
        responses_lib.PATCH,
        f"{REPO_URL}/issues/4",
        json={"number": 4, "body": "new", "type": {"name": "Feature"}},
    )

    result = _client().update_issue(4, body="new", issue_type="Feature")

    assert result["body"] == "new"
    assert len(patch.calls) == 1
    assert _request_body(patch.calls[0]) == {
        "body": "new",
        "type": "Feature",
    }


@responses_lib.activate
def test_ensure_label_exists_creates_missing_label() -> None:
    _register_repo()
    label = "status:needs-refinement"
    quoted = urllib.parse.quote(label, safe="")
    responses_lib.add(
        responses_lib.GET,
        f"{REPO_URL}/labels/{quoted}",
        status=404,
        json={"message": "Not Found"},
    )
    create = responses_lib.add(
        responses_lib.POST, f"{REPO_URL}/labels", status=201, json={"name": label}
    )

    _client().ensure_label_exists(label)

    assert len(create.calls) == 1
    body = _request_body(create.calls[0])
    assert body["name"] == label
    assert body["color"] == "1d76db"
    assert body["description"]


@responses_lib.activate
def test_ensure_label_exists_tolerates_concurrent_creation() -> None:
    _register_repo()
    label = "size:M"
    quoted = urllib.parse.quote(label, safe="")
    responses_lib.add(
        responses_lib.GET,
        f"{REPO_URL}/labels/{quoted}",
        status=404,
        json={"message": "Not Found"},
    )
    responses_lib.add(
        responses_lib.POST,
        f"{REPO_URL}/labels",
        status=422,
        json={"message": "Validation Failed", "errors": [{"code": "already_exists"}]},
    )

    # Must not raise: the concurrent creation is treated as success.
    _client().ensure_label_exists(label)


@responses_lib.activate
def test_ensure_label_exists_propagates_other_validation_errors() -> None:
    _register_repo()
    label = "invalid label"
    quoted = urllib.parse.quote(label, safe="")
    responses_lib.add(
        responses_lib.GET,
        f"{REPO_URL}/labels/{quoted}",
        status=404,
        json={"message": "Not Found"},
    )
    responses_lib.add(
        responses_lib.POST,
        f"{REPO_URL}/labels",
        status=422,
        json={"message": "Validation Failed", "errors": [{"code": "invalid"}]},
    )

    # A 422 that is not an already_exists race must surface as an error.
    with pytest.raises(GitHubClientError):
        _client().ensure_label_exists(label)


@responses_lib.activate
def test_ensure_label_exists_skips_when_present() -> None:
    _register_repo()
    label = "size:S"
    quoted = urllib.parse.quote(label, safe="")
    responses_lib.add(
        responses_lib.GET, f"{REPO_URL}/labels/{quoted}", json={"name": label}
    )

    _client().ensure_label_exists(label)

    # Only lookups were issued; no label was created.
    assert all(call.request.method == "GET" for call in responses_lib.calls)


@responses_lib.activate
def test_add_label_attaches_existing_label() -> None:
    _register_repo()
    label = "size:XS"
    quoted = urllib.parse.quote(label, safe="")
    responses_lib.add(
        responses_lib.GET, f"{REPO_URL}/labels/{quoted}", json={"name": label}
    )
    attach = responses_lib.add(
        responses_lib.POST, f"{REPO_URL}/issues/4/labels", json=[label]
    )

    _client().add_label(4, label)

    assert len(attach.calls) == 1
    assert _request_body(attach.calls[0]) == [label]


@responses_lib.activate
def test_remove_label_is_noop_when_absent() -> None:
    _register_repo()
    label = "size:M"
    quoted = urllib.parse.quote(label, safe="")
    responses_lib.add(
        responses_lib.DELETE,
        f"{REPO_URL}/issues/4/labels/{quoted}",
        status=404,
        json={"message": "Not Found"},
    )

    # Must not raise: removing an absent label is a no-op.
    _client().remove_label(4, label)


@responses_lib.activate
def test_remove_label_deletes_when_present() -> None:
    _register_repo()
    label = "size:M"
    quoted = urllib.parse.quote(label, safe="")
    delete = responses_lib.add(
        responses_lib.DELETE,
        f"{REPO_URL}/issues/4/labels/{quoted}",
        json={},
    )

    _client().remove_label(4, label)

    assert delete.calls


@responses_lib.activate
def test_remove_label_escapes_slash_in_name() -> None:
    _register_repo()
    label = "area/api"
    quoted = urllib.parse.quote(label, safe="")
    delete = responses_lib.add(
        responses_lib.DELETE,
        f"{REPO_URL}/issues/4/labels/{quoted}",
        json={},
    )

    _client().remove_label(4, label)

    # The whole label (slash included) must be a single path segment.
    url = delete.calls[0].request.url
    assert url is not None
    assert url.endswith("/labels/area%2Fapi")


@responses_lib.activate
def test_get_parent_issue_returns_payload() -> None:
    _register_repo()
    responses_lib.add(
        responses_lib.GET,
        f"{REPO_URL}/issues/4/parent",
        json={"number": 2, "id": 999},
    )

    parent = _client().get_parent_issue(4)

    assert parent is not None
    assert parent["number"] == 2
    assert parent["id"] == 999


@responses_lib.activate
def test_get_parent_issue_returns_none_on_404() -> None:
    _register_repo()
    responses_lib.add(
        responses_lib.GET,
        f"{REPO_URL}/issues/4/parent",
        status=404,
        json={"message": "Not Found"},
    )

    assert _client().get_parent_issue(4) is None


@responses_lib.activate
def test_get_sub_issues_returns_payloads() -> None:
    _register_repo()
    responses_lib.add(
        responses_lib.GET,
        f"{REPO_URL}/issues/2/sub_issues",
        json=[{"number": 4, "id": 111}, {"number": 5, "id": 222}],
    )

    sub_issues = _client().get_sub_issues(2)

    assert [sub["id"] for sub in sub_issues] == [111, 222]


@responses_lib.activate
def test_add_sub_issue_uses_internal_id() -> None:
    _register_repo()
    post = responses_lib.add(
        responses_lib.POST,
        f"{REPO_URL}/issues/2/sub_issues",
        status=201,
        json={"number": 4, "id": 111},
    )

    _client().add_sub_issue(2, 111)

    assert _request_body(post.calls[0]) == {"sub_issue_id": 111}


@responses_lib.activate
def test_get_issue_raises_typed_error_on_failure() -> None:
    _register_repo()
    responses_lib.add(
        responses_lib.GET,
        f"{REPO_URL}/issues/4",
        status=403,
        json={"message": "Forbidden"},
    )

    with pytest.raises(GitHubClientError) as exc_info:
        _client().get_issue(4)

    assert exc_info.value.status_code == 403


@pytest.mark.parametrize(
    ("method", "number", "path", "first_page", "second_page", "key"),
    [
        (
            "get_issue_comments",
            4,
            "/issues/4/comments",
            [{"id": 1, "body": "a"}, {"id": 2, "body": "b"}],
            [{"id": 3, "body": "c"}],
            "body",
        ),
        (
            "get_sub_issues",
            2,
            "/issues/2/sub_issues",
            [{"number": 4, "id": 111}],
            [{"number": 5, "id": 222}],
            "id",
        ),
    ],
)
@responses_lib.activate
def test_paginated_list_endpoints_follow_link_headers(
    method: str,
    number: int,
    path: str,
    first_page: list[dict[str, Any]],
    second_page: list[dict[str, Any]],
    key: str,
) -> None:
    _register_repo()
    base = f"{REPO_URL}{path}"
    # GitHub emits absolute next links (same host, no explicit port).
    next_url = f"https://api.github.com/repos/{REPO}{path}?page=2&per_page=100"
    seen: list[str] = []

    def _callback(request: Any) -> tuple[int, dict[str, str], str]:
        url = request.url or ""
        seen.append(url)
        if "page=2" in url:
            return 200, {"Content-Type": "application/json"}, json.dumps(second_page)
        return (
            200,
            {"Content-Type": "application/json", "Link": f'<{next_url}>; rel="next"'},
            json.dumps(first_page),
        )

    responses_lib.add_callback(responses_lib.GET, base, _callback)

    result = getattr(_client(), method)(number)

    assert [item[key] for item in result] == [
        item[key] for item in [*first_page, *second_page]
    ]
    # Exactly two requests: the first page, then the link-derived second page.
    assert len(seen) == 2
    assert seen[0].endswith("?per_page=100")
    # The next URL is followed verbatim, its query parameters preserved.
    assert seen[1].endswith("?page=2&per_page=100")
