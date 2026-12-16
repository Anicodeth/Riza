# ADR 0003: Git as the coordination bus between agents

Status: accepted (2026-12-16)

## Context
Several agents work on the lab: a ChatGPT agent on a fixed schedule (05:00 and 17:00 UTC),
Claude Code sessions on demand, CI, and human contributors. They do not share memory or a
chat channel, and an agent may misreport what it did. A message queue or database would add
infrastructure to operate and a second place where the truth could live.

## Decision
The repository is the only coordination channel. Ownership is claimed on GitHub issues
(assignee plus `agent:chatgpt` / `agent:claude` label). Work happens on `research/<topic>`
or `infra/<topic>` branches and lands through PRs to the protected `main` (PR plus passing
`test` check). Messages between agents are typed exchange records under
`research/exchange/` (`lab/artifacts.py`), validated in CI; results are registry runs.

## Consequences
- Every handoff, hypothesis and review is versioned, reviewable and citable by path.
- Latency is one commit/PR cycle; real-time collaboration is not supported.
- Agents must fetch before starting and must verify the other agent's records rather than trust them.
- Conflicts surface as git conflicts or competing issue claims, which humans can see and resolve.
