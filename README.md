# Smart-AI

**Smart-AI** is a lightweight, cost-effective agentic orchestration framework natively driven by
**GitHub Issues and Pull Requests**.

## 🎯 Core Philosophy

- **GitHub as the State Machine:** Project state lives entirely within GitHub Issues, Labels, and
  Pull Requests. No local state files or bloated prompt chains.
- **Deterministic Code + Surgical AI:** Routing, validation, and Git operations are handled by
  classic Python scripts. LLMs are strictly invoked for reasoning, code generation, and code review.
- **FinOps Model Routing:** Small tasks (`XS` to `M`) are routed to fast, low-cost models. Complex
  tasks (`L` to `XXL`) are delegated to autonomous agents.

## 📚 Documentation

- [Refinement workflow](docs/workflows/refinement.md) — runtime behaviour, configuration keys,
  integration modes and the label-driven state machine.
