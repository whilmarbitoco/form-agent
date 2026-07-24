# form_agent.joy — vendored joy-agent engine

This package is a vendored copy of **joy-agent**, the 6-stage agentic pipeline
open-sourced from the KLIMA undergraduate thesis (Bitoco, 2026).

- Upstream: https://github.com/whilmarbitoco/joy-agent
- License: MIT (see [LICENSE](LICENSE) in this directory)

`form_agent/pipeline` builds on these primitives (`Stage`, `StageContext`,
`ToolContext`, `MemoryModule`, `BudgetContextManager`, …). It is vendored rather
than installed as a dependency so `form-agent` is a single self-contained package.

**Do not edit generically.** This is upstream code; keep it in sync with the
joy-agent repo rather than diverging. It is excluded from this project's
ruff/mypy passes for that reason.
