# Agent Development Guidelines (AGENTS.md)

You are contributing to **Smart-AI**, a GitHub-native agentic orchestrator built on GitHub Actions
and Python.

## Strict Architectural Principles

1. **Prompt Sobriety:** System prompts must remain concise (under 50 lines). Any deterministic logic
   (YAML parsing, GitHub API calls, label validation) must be written in standard Python code, never
   delegated to an LLM prompt.
2. **Idempotency:** Every script triggered by a GitHub label or event must be safely re-runnable
   without corrupting the issue or repository state.
3. **Zero Heavy Dependencies:** Rely on lightweight standard libraries and focused, widely-used SDKs
   (`PyGithub`, `litellm`, `httpx`, `PyYAML`, `pydantic`, GitHub CLI `gh`) rather than bloated
   agentic frameworks (no LangChain).
4. **Centralized Governance:** Never hardcode model names, API endpoints, or size thresholds in
   scripts. All rules must dynamically read from `.smartai/config.yaml` (falling back to bundled
   package defaults in `src/smart_ai/defaults/`).

## Dogfooding & Self-Hosting Boundaries

- **Context Separation:** Smart-AI builds itself. Strictly distinguish between the **framework
  codebase** you are editing (`src/smart_ai/`) and the **live operational workflows** running this
  repository (`.github/workflows/`, `.smartai/config.yaml`).
- **Self-Protection:** Never modify live `.github/workflows/` or `.smartai/config.yaml` unless
  explicitly instructed by the issue specification, as breaking them will halt the automated
  pipeline.
- **Eat Your Own Dogfood:** Any new feature implemented in `src/smart_ai/` must remain generic and
  configuration-driven—never hardcode Smart-AI repository specifics inside the core Python package.

## Code & Workflow Conventions

- **Runtime:** Python 3.11+ executable natively inside GitHub Actions runners (managed via Poetry
  with `pyproject.toml` and `poetry.lock`).
- **Automated Linting & Formatting (Lefthook):** Do **not** run linters or formatters (`ruff`,
  `prettier`, etc.) manually via shell commands. Ensure Git hooks are active via `lefthook install`;
  formatting and lint checks execute automatically on `git commit` (focus manual runs on `pytest`).
- **Observability:** Every workflow step must output clear logs detailing the selected model,
  estimated token cost, and state transitions performed.
- **Atomic Changes:** Keep Pull Requests small, focused on a single issue, and accompanied by
  `pytest` unit tests for deterministic logic.
- **Concise Docstrings:** Document every public module, class, method and constructor. Module
  docstrings may open with a short contextual overview (a few lines) before structured sections;
  member docstrings stay terse (one-line summary plus only the useful `Args`/`Attributes`/
  `Raises`/`Example`). State intent and edge cases—never restate the code and never pad.

## Git Branching & Commit Strategy

- **Base Branch:** Standard atomic tasks (`size <= max_dev_size`) branch off and target the base
  branch. `develop` is the conventional integration branch; this repository has none and uses `main`
  instead.
- **Epic Integration Branches:** When an Epic (`size > max_dev_size`) is split into sub-issues,
  create an integration branch (`epic/<issue-id>-<slug>`) from the base branch. All sub-issue PRs
  must target this Epic branch, which is merged into the base branch only once all sub-issues are
  completed.
- **Conventional Commits:** Follow [Conventional Commits](https://conventionalcommits.org) (`feat:`,
  `fix:`, `docs:`, `test:`, `refactor:`, `chore:`). Never mix functional code with environment, CI,
  or editor maintenance (`chore:`) in the same commit.
- **Linear History (Rebase & Merge):** Clean up WIP commits before review. Use **Rebase and merge**
  for sub-issue PRs into Epic branches, and consolidate scattered `chore:` commits before using
  **Rebase and merge** from an Epic branch into the base branch.
- **Always Open the PR:** A task is not delivered until its pull request exists. Once the branch is
  committed and pushed, open the PR automatically—never wait for a further confirmation. Target the
  Epic integration branch for sub-issues and the base branch for standard atomic tasks. Use a
  Conventional Commits title, and a body containing a short summary, the acceptance-criteria
  checklist, the test evidence (e.g. `pytest` output) and a `Closes #<issue>` line. Use the GitHub
  CLI (`gh pr create`).

## Pull Request Collaboration

- **Close the Loop:** When addressing review feedback on the current PR, reply on each relevant
  thread citing the fixing commit, then post one short summary comment once the round is done.
- **Reply, Do Not Resolve:** Never resolve or dismiss someone else's review threads; reply instead
  and let the author resolve them.
- **Concise & Factual:** PR comments state what changed, in which commit, and why—no diff restating
  and no filler.
- **Stay in Scope:** Only comment on the PR currently being worked on, never on unrelated ones.
