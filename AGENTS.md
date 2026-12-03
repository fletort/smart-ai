# Agent Development Guidelines (AGENTS.md)

You are contributing to **Smart-AI**, a GitHub-native agentic orchestrator built on GitHub Actions
and Python.

## Strict Architectural Principles

1. **Prompt Sobriety:** System prompts must remain concise (under 50 lines). Any deterministic logic
   (YAML parsing, GitHub API calls, label validation) must be written in standard Python code, never
   delegated to an LLM prompt.
2. **Idempotency:** Every script triggered by a GitHub label or event must be safely re-runnable
   without corrupting the issue or repository state.
3. **Zero Heavy Dependencies:** Rely on lightweight standard libraries and direct API calls
   (`httpx`, `PyYAML`, `pydantic`, GitHub CLI `gh`) rather than bloated agentic frameworks (no
   LangChain).
4. **Centralized Governance:** Never hardcode model names, API endpoints, or size thresholds in
   scripts. All rules must be dynamically read from `.smartai/config.yaml`.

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

- **Runtime:** Python 3.11+ executable natively inside GitHub Actions runners (managed via `uv` or
  `pip` with `pyproject.toml`).
- **Observability:** Every workflow step must output clear logs detailing the selected model,
  estimated token cost, and state transitions performed.
- **Atomic Changes:** Keep Pull Requests small, focused on a single issue, and accompanied by
  `pytest` unit tests for deterministic logic.
