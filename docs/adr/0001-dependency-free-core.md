# ADR 0001: Dependency-free core

Status: accepted (2026-12-16)

## Context
The lab's core (`lab/`: registry, exchange records, evidence gates, metadata discovery,
agent adapters, pipeline) is run by CI, the scheduled research workflow, the Vercel build,
the ChatGPT agent and Claude Code sessions on Linux, macOS and Windows. Every third-party
dependency adds an install step, a supply-chain surface, version drift between agents and
a way for provenance hashes to differ across machines. Trained-model experiments do need
PyTorch, NumPy and SciPy.

## Decision
`lab/` and `tests/` for the core use the Python 3.11+ standard library only
(`pyproject.toml` keeps `dependencies = []`). HTTP uses `urllib`, provider adapters are
hand-written against documented wire formats, memory probes use `resource`, `ctypes` or
`tracemalloc`. Heavy experiments live under `experiments/<topic>/`, pin their packages in
`requirements-research.txt` / the `research` extra, and declare them through
`registry.run(..., packages=[...])` so their versions are recorded.

## Consequences
- `python -m lab run`, `verify` and `exchange validate` work on a bare Python install and in CI in seconds.
- We maintain small amounts of code a library would provide (HTTP adapters, JSON validation); each piece is unit-tested without network access.
- Provider API changes are not absorbed by an SDK upgrade; adapters must be checked against provider docs when they change.
- A core change that seems to need a dependency requires a new ADR.
