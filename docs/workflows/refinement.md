# Refinement workflow

The refinement workflow turns a raw GitHub issue into an implementable technical specification — or,
when the issue is too ambiguous, a focused list of open questions. It is the first step of the
Smart-AI state machine and is triggered solely by the `status:needs-refinement` label.

This page documents the runtime behaviour, the configuration keys, both integration modes, the
clarification loop, and the design decisions taken while building the workflow.

## Overview

For a labelled issue, the workflow:

1. gathers repository context (file tree and `AGENTS.md`) and the full issue discussion;
2. hands the model a bounded, read-only tool loop (`list_files`, `read_file`, `search_text`) so it
   can inspect existing modules, signatures and conventions before drafting;
3. asks the configured LLM to draft a `## Technical Specification` ending with an
   `ESTIMATED_SIZE: <XS|S|M|L|XL|XXL>` footer, or a `## Open Questions` section ending with
   `NEEDS_CLARIFICATION: true`;
4. upserts the generated section into the issue body, preserving the original `## Goal` and any
   human-authored content;
5. applies the matching `size:*` label when a valid estimate is produced;
6. transitions the issue to `status:needs-triage` or `status:needs-human-review`.

The workflow never splits an issue into sub-issues and never touches assignees.

## State machine

```mermaid
stateDiagram-v2
    [*] --> needs_refinement: Raw Issue

    state "status:needs-refinement" as needs_refinement
    state "status:needs-human-review" as human_review
    state "status:needs-triage" as needs_triage

    needs_refinement --> human_review: auto_approve = false OR open questions
    needs_refinement --> needs_triage: auto_approve = true (no open questions)
    human_review --> needs_triage: Human approves spec
    human_review --> needs_refinement: Human answers questions (re-trigger)
```

The workflow aborts without side effects when `status:needs-refinement` is absent at runtime, so it
is always safe to re-trigger.

## Configuration

Settings are resolved from two layers: the bundled defaults shipped inside the package
(`src/smart_ai/defaults/config.example.yaml`) and an optional `.smartai/config.yaml` file at the
root of the target repository. The local file is deep-merged over the defaults, so only the keys you
override need to be declared, and a repository without `.smartai/` runs on the defaults alone.

### `llm`

| Key               | Default                        | Description                                                                                             |
| ----------------- | ------------------------------ | ------------------------------------------------------------------------------------------------------- |
| `llm.provider`    | `openrouter`                   | Inference provider. `openrouter` is the only provider supported in v1; any other value raises an error. |
| `llm.model`       | `openai/gpt-4o-mini`           | Model slug sent to the provider (`vendor/model`).                                                       |
| `llm.temperature` | `0.2`                          | Sampling temperature applied to every completion.                                                       |
| `llm.api_base`    | `https://openrouter.ai/api/v1` | Provider API base URL. Override it to target a proxy or a self-hosted gateway.                          |

### `refinement`

| Key                             | Default                      | Description                                                                                                                                                                                                                                                                                                                                                                          |
| ------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `refinement.auto_approve`       | `false`                      | When `true`, a specification with no open questions skips manual review and goes straight to `status:needs-triage`. Sizing is opportunistic and does not gate the transition. Only the literal boolean `true` enables it.                                                                                                                                                            |
| `refinement.template`           | `default`                    | Template mode: `default` (bundled template), `free` (no template), or a path to a custom template file such as `.smartai/templates/technical_spec.md`.                                                                                                                                                                                                                               |
| `refinement.min_goal_chars`     | `15`                         | Minimum non-whitespace characters of intent (title + `## Goal`) required before the model is asked to draft a spec. Below it, with an empty discussion, the issue is routed to `status:needs-human-review` with `## Open Questions` instead of a guessed spec.                                                                                                                       |
| `refinement.max_tool_turns`     | `6`                          | Maximum number of read-only tool-calling turns (`list_files`, `read_file`, `search_text`) the model may take to inspect the repository before it must answer. Once the bound is reached the loop forces a tool-free answer, so a runaway model cannot burn the token budget. A missing or malformed value (non-integer, boolean, float, zero or negative) falls back to the default. |
| `refinement.headings.goal`      | `## Goal`                    | Heading that delimits the issue intent section.                                                                                                                                                                                                                                                                                                                                      |
| `refinement.headings.spec`      | `## Technical Specification` | Fallback heading for the generated specification; the resolved template's first H2 takes precedence.                                                                                                                                                                                                                                                                                 |
| `refinement.headings.questions` | `## Open Questions`          | Heading of the generated clarification section.                                                                                                                                                                                                                                                                                                                                      |

## Skills

The system prompt driving the refinement model lives in a reusable Markdown **skill** rather than in
code, so it can be reviewed on its own, shared with local assistants and regression-tested in
isolation.

Skills resolve in two layers, mirroring the configuration:

1. the bundled skill shipped inside the package (`src/smart_ai/defaults/skills/<workflow>.md`); and
2. an optional `.smartai/skills/<workflow>.md` file at the root of the target repository, which
   overrides the bundled default cleanly.

The refinement workflow loads `.smartai/skills/refinement.md` when present and falls back to the
bundled `refinement` skill otherwise, so a repository without `.smartai/skills/` keeps working
unchanged. Two placeholders are substituted when the skill is rendered: `{spec}` and `{questions}`
receive the resolved specification and clarification headings.

Keep a custom skill within the AGENTS.md prompt-sobriety guideline (50 lines or fewer); the loader
logs a warning when a resolved skill exceeds it.

### Prompt evaluation

Skill behaviour is regression-tested with [Promptfoo](https://www.promptfoo.dev), a development-only
harness declared as an npm dev dependency and never as a Python runtime dependency. The suite in
`promptfoo/promptfooconfig.yaml` loads the bundled skill directly, exposes the read-only
`list_files`/`read_file`/`search_text` tools on the codebase-grounded test, and checks a
codebase-grounded issue (the model must call a read-only tool, asserted on the emitted tool name), a
clear self-contained issue (a specification ending with `ESTIMATED_SIZE`), and an ambiguous or empty
issue (`## Open Questions` with `NEEDS_CLARIFICATION: true`):

```bash
export OPENROUTER_API_KEY=sk-or-...
npx promptfoo eval -c promptfoo/promptfooconfig.yaml
```

For the Key, you can also use an .env file.

## Integration modes

### Reusable workflow

Call the workflow that lives in the Smart-AI repository:

```yaml
name: Refine issues

on:
  issues:
    types: [labeled]

permissions:
  contents: read
  issues: write

jobs:
  refine:
    if: github.event.label.name == 'status:needs-refinement'
    uses: fletort/smart-ai/.github/workflows/smart-ai.yml@main
    with:
      issue-number: ${{ github.event.issue.number }}
    secrets:
      OPENROUTER_API_KEY: ${{ secrets.OPENROUTER_API_KEY }}
```

The called workflow installs Smart-AI from a git ref (the optional `smart-ai-ref` input, default
`main`) with `uv pip install --system "git+https://github.com/fletort/smart-ai@<ref>"`, and inherits
the caller's `GITHUB_TOKEN`, so the caller must grant `issues: write` and `contents: read`. Only
`OPENROUTER_API_KEY` needs to be forwarded explicitly: `secrets.GITHUB_TOKEN` is available to the
called workflow without declaration. Pin the workflow reference (`@<commit>` or `@<tag>`) and an
immutable `smart-ai-ref` in production; `main` is only the temporary default until a release exists.

### Local copy

Copy the workflow into your repository and commit it:

```bash
mkdir -p .github/workflows
curl -fsSL \
  https://raw.githubusercontent.com/fletort/smart-ai/main/.github/workflows/smart-ai.yml \
  -o .github/workflows/smart-ai.yml
```

It is the same file the reusable mode calls, so the two modes never drift apart. When it runs in
your repository it installs Smart-AI from a git ref and triggers directly on the label. The install
step resolves the ref as `SMART_AI_REF: ${{ inputs.smart-ai-ref || 'main' }}`; a local copy has no
`smart-ai-ref` input, so **that `'main'` fallback is what controls the ref** — edit it to pin
another revision. Add an `OPENROUTER_API_KEY` repository secret, then apply
`status:needs-refinement` to an issue.

## Clarification loop and re-runs

When the issue is ambiguous, the workflow writes a `## Open Questions` section and routes the issue
to `status:needs-human-review`. A human answers in the issue comments and re-applies
`status:needs-refinement`; the next run folds the previous questions and the discussion into the
prompt and replaces the generated section with a specification.

Generated content is wrapped between `<!-- smart-ai:refinement:start -->` and
`<!-- smart-ai:refinement:end -->` markers. Re-runs remove that block and append a fresh one, so the
section is always replaced rather than duplicated, whatever its heading. Bodies produced before the
markers existed are still upgraded cleanly through heading-based removal.

Runs targeting the same issue share a `concurrency` group, so overlapping refinements are serialized
instead of racing on the issue body and its labels; an in-progress mutation is never cancelled.

## Design decisions

### Configuration and templates

- The specification heading is derived from the first H2 of the resolved template, so a custom or
  `free` template drives its own heading; `refinement.headings` only provides fallbacks (`spec`) and
  the `goal`/`questions` headings.
- `refinement.template: free` resolves to no template and lets the model structure the specification
  freely while keeping the heading and the footer.
- The label guard runs before template resolution, so a non-triggered issue never fails on a missing
  custom template; a custom path that does not exist raises `FileNotFoundError` when the workflow
  actually runs.

### Skills and prompts

- System prompts are externalised as Markdown skills, so they can be customised per repository
  (`.smartai/skills/<workflow>.md`) without forking Smart-AI and regression-tested independently of
  the workflow code.
- Resolution mirrors the configuration layers: a local skill wins, the bundled skill is the
  fallback, and a repository without `.smartai/skills/` is unaffected.
- The `{spec}` and `{questions}` placeholders keep the skill decoupled from the resolved headings,
  so a custom template or `refinement.headings` override still drives the prompt.
- Promptfoo stays a development-only harness (npm dev dependency); no Python runtime dependency is
  added for evaluations.

### Supply chain and pinning

- Reusable callers and local copies install Smart-AI from a git ref. The default tracks the `main`
  branch until a release tag exists, so production consumers should pin an immutable commit (or
  release tag) through `smart-ai-ref` or their copy's `SMART_AI_REF` default.
- The install mode is chosen by repository identity: the Smart-AI source repository
  (`github.repository == 'fletort/smart-ai'`) runs its own code with `uv pip install --system .`,
  every other repository installs Smart-AI from the git ref. It is never inferred from an incidental
  file path in the checkout.

### GitHub client

- The client is built on PyGithub rather than raw HTTP: authentication, retries and pagination are
  delegated to the SDK.
- Retries use `GithubRetry(total=3)`, which keeps PyGithub's GitHub-aware policy (HTTP `5xx` plus
  `403` rate limits carrying `Retry-After`).
- Label creation is idempotent: a `422` is tolerated only when it carries the `already_exists` code,
  other validation errors surface as `GitHubClientError`. Label names are URL-encoded with `safe=""`
  so a name such as `area/api` stays a single path segment.

### LLM client

- Providers are resolved from configuration by a factory; the workflow depends only on
  `BaseLLMClient`, so new providers can be added without touching workflow code. Unknown providers
  raise `NotImplementedError`.
- `llm.api_base` is part of the bundled defaults and forwarded by the factory, so endpoint
  governance lives in configuration rather than in code.

### Refinement engine

- Only content outside fenced code blocks delimits a section: a `## ...` line inside a code sample
  is never treated as a boundary.
- Inner H2 (`##`) headings in generated content are demoted to H3 (`###`) so the block stays a
  single H2 section and can be replaced wholesale on re-runs.
- Machine-readable footers (`ESTIMATED_SIZE`, `NEEDS_CLARIFICATION`) are read and stripped only when
  they form the trailing run of lines outside a fence; fenced or mid-document examples are
  preserved.
- A response with no content beyond its heading is rejected before the issue is mutated, so an empty
  result never erases a previous section or advances the state.
- The issue is re-fetched before mutation and the run aborts when the body changed during
  generation, so concurrent human edits are never overwritten.
- The destination `status:*` label is attached before `status:needs-refinement` is removed, so a
  failure during label assignment can be retried. Any obsolete destination state is cleared so
  exactly one `status:*` remains.
- On a re-refinement, the existing `## Open Questions` section and the issue title are folded into
  the prompt, so numbered answers keep their context and a title-only issue still reaches the model.
- A deterministic guardrail runs before the model: when the issue title and Goal carry fewer than
  `refinement.min_goal_chars` (default `15`) non-whitespace characters and the discussion is empty,
  no completion is requested. The workflow writes a standard `## Open Questions` section and routes
  the issue to `status:needs-human-review`, so the model never invents a task for an empty issue. A
  concise, self-contained title (e.g. `Fix typo in README.md`) still clears the bar and is refined.
  A missing or malformed `min_goal_chars` (non-integer, boolean, negative or `null`) falls back to
  the default with a warning, so a bad override can never break the run.
- The model is given a bounded, read-only tool loop: `run_refinement` builds the
  `(schemas, executor)` pair with `build_repo_tool_executor(repo_root)` and calls
  `generate_with_tools(..., max_turns=refinement.max_tool_turns)`. The executor is sandboxed to the
  repository root, so the model can confirm real paths, signatures and conventions before drafting.
  `search_text` runs its scan in a short-lived, killable worker process bounded by a timeout, so a
  model-supplied catastrophic regex cannot stall the workflow; the executor signature is unchanged,
  making the subprocess transparent to the loop.
- `refinement.max_tool_turns` is validated like `min_goal_chars`: a missing or malformed value
  (non-integer, boolean, float, zero or negative) falls back to the default (`6`) with a warning, so
  a bad override can neither disable the tool loop nor raise while it is wired.
