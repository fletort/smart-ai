"""GitHub API client for Smart-AI.

This module wraps :mod:`github` (PyGithub) behind a small, purpose-built
facade so the workflow code never has to deal with lazy attribute loading,
native sub-issue identifiers or label auto-creation details. Every method is
idempotent and safe to re-run, as required by the Smart-AI architecture.

Only the operations needed by Smart-AI are exposed:

* reading and updating issues (including the native issue ``type``);
* reading issue comments;
* managing labels, auto-creating missing ones with sensible colors;
* reading and writing the native parent/sub-issue hierarchy.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any, TypeVar
from urllib.parse import quote

from github import Auth, Github, GithubException, GithubRetry

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: Default colors by label name prefix. ``status:*`` labels describe the
#: workflow state machine while ``size:*`` labels describe the estimated
#: effort; distinct colors keep the issue board readable at a glance.
LABEL_COLORS: dict[str, str] = {
    "status": "1d76db",
    "size": "c5def5",
}
#: Fallback color used for labels whose prefix is unknown.
DEFAULT_LABEL_COLOR = "ededed"
#: Human readable descriptions by label name prefix.
LABEL_DESCRIPTIONS: dict[str, str] = {
    "status": "Smart-AI workflow state",
    "size": "Smart-AI estimated effort",
}
#: Fallback description used for labels whose prefix is unknown.
DEFAULT_LABEL_DESCRIPTION = "Managed by Smart-AI"

#: HTTP status returned by GitHub when a resource does not exist.
_HTTP_NOT_FOUND = 404
#: HTTP status returned by GitHub when creating an already existing label.
_HTTP_UNPROCESSABLE_ENTITY = 422
#: Number of automatic retries performed by PyGithub on transient errors.
_DEFAULT_RETRIES = 3
#: Page size requested when following paginated list endpoints.
_PAGE_SIZE = 100


class GitHubClientError(RuntimeError):
    """Raised when the GitHub API returns an unexpected error.

    Attributes:
        status_code: HTTP status returned by GitHub when available, or ``None``
            when the error did not originate from a response.
    """

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        """Build the error.

        Args:
            message: Human readable description of the failure.
            status_code: HTTP status code returned by the GitHub API, if any.
        """
        super().__init__(message)
        self.status_code = status_code


def _label_prefix(name: str) -> str:
    """Return the prefix of a ``prefix:suffix`` label (the whole name otherwise)."""
    return name.split(":", 1)[0]


def _label_color(name: str) -> str:
    """Return the default color for ``name`` based on its prefix."""
    return LABEL_COLORS.get(_label_prefix(name), DEFAULT_LABEL_COLOR)


def _label_description(name: str) -> str:
    """Return the default description for ``name`` based on its prefix."""
    return LABEL_DESCRIPTIONS.get(_label_prefix(name), DEFAULT_LABEL_DESCRIPTION)


def _next_link(headers: dict[str, Any]) -> str | None:
    """Return the ``rel="next"`` URL from a ``Link`` header, if present."""
    link = next(
        (value for key, value in headers.items() if key.lower() == "link"), None
    )
    if not link:
        return None
    for part in link.split(","):
        url_part, *params = part.split(";")
        if any(param.strip() == 'rel="next"' for param in params):
            return url_part.strip().strip("<>")
    return None


def _is_already_exists(exc: GithubException) -> bool:
    """Return ``True`` when a 422 error carries GitHub's ``already_exists`` code.

    GitHub answers a concurrent label creation with HTTP 422 and an ``errors``
    list whose entry uses ``code: already_exists``. Any other 422 (for example
    an invalid label name) must surface as a real failure.
    """
    data = exc.data
    errors = data.get("errors") if isinstance(data, dict) else None
    if not isinstance(errors, list):
        return False
    return any(
        isinstance(error, dict) and error.get("code") == "already_exists"
        for error in errors
    )


class GitHubClient:
    """Thin, idempotent facade over the GitHub REST API.

    Every method is safe to re-run: no operation corrupts repository state and
    missing labels are created on demand. All GitHub errors are translated
    into :class:`GitHubClientError`.

    Attributes:
        token: The resolved authentication token.
        repository: The resolved ``"owner/repo"`` slug.

    Example:
        Read an issue and its native type::

            client = GitHubClient(repository="octo/demo")
            issue = client.get_issue(4)
            issue_type = issue["type"]["name"]
    """

    def __init__(
        self,
        token: str | None = None,
        repository: str | None = None,
        *,
        github: Github | None = None,
    ) -> None:
        """Resolve the target repository and build the PyGithub client.

        Args:
            token: GitHub token; falls back to the ``GITHUB_TOKEN`` environment
                variable.
            repository: Target repository as ``"owner/repo"``; falls back to
                the ``GITHUB_REPOSITORY`` environment variable.
            github: A pre-built :class:`github.Github` instance. Injected in
                tests to avoid real HTTP calls; built automatically when
                omitted.

        Raises:
            GitHubClientError: If the token or repository is missing, or if the
                repository lookup fails (e.g. expired token, no repository
                access).
        """
        token = token or os.environ.get("GITHUB_TOKEN")
        repository = repository or os.environ.get("GITHUB_REPOSITORY")
        if not token:
            raise GitHubClientError(
                "Missing GitHub token (set GITHUB_TOKEN or pass token)."
            )
        if not repository:
            raise GitHubClientError(
                "Missing repository (set GITHUB_REPOSITORY or pass repository)."
            )
        self.token = token
        self.repository = repository
        self._github = github or self._build_github(token)
        # Route the lookup through _call so an expired token or an inaccessible
        # repository surfaces as GitHubClientError instead of a raw error.
        self._repo = self._call(lambda: self._github.get_repo(repository))

    @staticmethod
    def _build_github(token: str) -> Github:
        """Return a :class:`github.Github` authenticated against ``token``.

        ``GITHUB_API_URL`` is honoured so the client also works against a
        GitHub Enterprise Server instance.
        """
        kwargs: dict[str, Any] = {
            "auth": Auth.Token(token),
            # GithubRetry keeps PyGithub's GitHub-aware policy (5xx plus 403
            # rate limits carrying a Retry-After) instead of a bare counter.
            "retry": GithubRetry(total=_DEFAULT_RETRIES),
        }
        base_url = os.environ.get("GITHUB_API_URL")
        if base_url:
            kwargs["base_url"] = base_url
        return Github(**kwargs)

    def _call(self, func: Callable[[], _T]) -> _T:
        """Run ``func`` and translate any GitHub error into a typed exception."""
        try:
            return func()
        except GithubException as exc:
            raise GitHubClientError(
                f"GitHub API error {exc.status}: {exc.data}",
                status_code=exc.status,
            ) from exc

    def _get_paginated(self, url: str) -> list[dict[str, Any]]:
        """GET ``url``, following ``Link: rel="next"`` pagination.

        Returns the raw JSON items from every page. Used for list endpoints
        (comments, sub-issues) whose PyGithub wrappers expose lazily-loaded,
        incomplete objects.
        """
        results: list[dict[str, Any]] = []
        next_url: str | None = url
        parameters: dict[str, Any] | None = {"per_page": _PAGE_SIZE}
        while next_url:
            headers, data = self._repo._requester.requestJsonAndCheck(
                "GET", next_url, parameters=parameters
            )
            if isinstance(data, list):
                results.extend(data)
            next_url = _next_link(headers)
            parameters = None
        return results

    def get_issue(self, issue_number: int) -> dict[str, Any]:
        """Return the raw payload of ``issue_number``.

        The payload contains the internal ``id`` (the value required as a
        sub-issue identifier) and the native ``type`` field.
        """
        return self._call(lambda: self._repo.get_issue(issue_number).raw_data)

    def get_issue_comments(self, issue_number: int) -> list[dict[str, Any]]:
        """Return every comment of ``issue_number`` as raw payloads."""
        url = f"{self._repo.url}/issues/{issue_number}/comments"
        return self._call(lambda: self._get_paginated(url))

    def update_issue(
        self,
        issue_number: int,
        body: str | None = None,
        issue_type: str | None = None,
    ) -> dict[str, Any]:
        """Update the body and/or the native ``type`` of ``issue_number``.

        Both fields are sent through a single ``PATCH`` call, which also
        covers the native issue ``type`` that PyGithub's ``Issue.edit`` does
        not expose. When neither field is provided the issue is fetched as-is.
        """
        payload: dict[str, Any] = {}
        if body is not None:
            payload["body"] = body
        if issue_type is not None:
            payload["type"] = issue_type
        if not payload:
            return self.get_issue(issue_number)
        url = f"{self._repo.url}/issues/{issue_number}"
        _headers, data = self._call(
            lambda: self._repo._requester.requestJsonAndCheck(
                "PATCH", url, input=payload
            )
        )
        return data

    def ensure_label_exists(self, name: str) -> None:
        """Create ``name`` when it is missing, idempotently.

        A concurrent run may create the same label first; GitHub then answers
        HTTP 422 ``already_exists``, which is treated as success.
        """
        url = f"{self._repo.url}/labels/{quote(name, safe='')}"
        try:
            self._repo._requester.requestJsonAndCheck("GET", url)
            return
        except GithubException as exc:
            if exc.status != _HTTP_NOT_FOUND:
                raise GitHubClientError(
                    f"Failed to look up label {name!r} (status {exc.status}).",
                    status_code=exc.status,
                ) from exc
        try:
            self._repo.create_label(name, _label_color(name), _label_description(name))
            logger.info(
                "Created missing label %r (color=%s).", name, _label_color(name)
            )
        except GithubException as exc:
            if exc.status == _HTTP_UNPROCESSABLE_ENTITY and _is_already_exists(exc):
                logger.info(
                    "Label %r already exists (concurrent run); continuing.", name
                )
                return
            raise GitHubClientError(
                f"Failed to create label {name!r} (status {exc.status}).",
                status_code=exc.status,
            ) from exc

    def add_label(self, issue_number: int, label: str) -> None:
        """Attach ``label`` to ``issue_number``, creating it when missing."""
        self.ensure_label_exists(label)
        url = f"{self._repo.url}/issues/{issue_number}/labels"
        self._call(
            lambda: self._repo._requester.requestJsonAndCheck(
                "POST", url, input=[label]
            )
        )
        logger.info("Added label %r to issue #%s.", label, issue_number)

    def remove_label(self, issue_number: int, label: str) -> None:
        """Detach ``label`` from ``issue_number``; a missing label is a no-op."""
        url = f"{self._repo.url}/issues/{issue_number}/labels/{quote(label, safe='')}"
        try:
            self._repo._requester.requestJsonAndCheck("DELETE", url)
        except GithubException as exc:
            if exc.status == _HTTP_NOT_FOUND:
                logger.info(
                    "Label %r absent from issue #%s; nothing to remove.",
                    label,
                    issue_number,
                )
                return
            raise GitHubClientError(
                f"Failed to remove label {label!r} from issue #{issue_number} "
                f"(status {exc.status}).",
                status_code=exc.status,
            ) from exc
        logger.info("Removed label %r from issue #%s.", label, issue_number)

    def get_parent_issue(self, issue_number: int) -> dict[str, Any] | None:
        """Return the parent of ``issue_number`` or ``None`` when it has none."""
        url = f"{self._repo.url}/issues/{issue_number}/parent"
        try:
            _headers, data = self._repo._requester.requestJsonAndCheck("GET", url)
        except GithubException as exc:
            if exc.status == _HTTP_NOT_FOUND:
                return None
            raise GitHubClientError(
                f"Failed to fetch the parent of issue #{issue_number} "
                f"(status {exc.status}).",
                status_code=exc.status,
            ) from exc
        return data

    def get_sub_issues(self, issue_number: int) -> list[dict[str, Any]]:
        """Return every native sub-issue of ``issue_number`` as raw payloads."""
        url = f"{self._repo.url}/issues/{issue_number}/sub_issues"
        return self._call(lambda: self._get_paginated(url))

    def add_sub_issue(self, parent_number: int, sub_issue_id: int) -> None:
        """Attach an existing issue to ``parent_number`` as a native sub-issue.

        Args:
            parent_number: The repository ``number`` of the parent issue.
            sub_issue_id: The child issue's **internal database ``id``**
                (``issue["id"]``), *not* its repository ``number``. GitHub's
                ``POST .../sub_issues`` endpoint only accepts the internal id.
        """
        url = f"{self._repo.url}/issues/{parent_number}/sub_issues"
        self._call(
            lambda: self._repo._requester.requestJsonAndCheck(
                "POST", url, input={"sub_issue_id": sub_issue_id}
            )
        )
        logger.info(
            "Attached sub-issue id=%s to parent #%s.", sub_issue_id, parent_number
        )
