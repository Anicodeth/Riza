# ADR 0005: A small trusted kernel and research programs as modules

Status: proposed (2026-12-17)

## Context
The charter names five priorities: reliability, graph learning, compositional reasoning,
efficient architectures and synthetic-data quality. Work in each grows its own code
(`experiments/calibration/`, `experiments/gnn/`, `mathematical-proofs/useful-depth/`), records,
summaries, publications and website pages. Nothing said which domain owned which record. A new
experiment family, a summary with the wrong domain or a publication citing another domain's
runs went unnoticed. A shared invariant, such as the rule that every run is registered, was
only as strong as the most careless domain's code.

Large modular business systems solve the same problem with a small trusted kernel and modules
that declare what they own in a manifest. The kernel enforces invariants at the lowest layer, so
module code that skips the helpers still cannot break them.

## Decision
**Kernel.** `lab/` is the trusted kernel: the registry and its hash chain (ADR 0002, ADR 0006),
exchange records (ADR 0003), the review gate, the lifecycle (ADR 0004), program manifests and
the integrity suite. It is standard-library only (ADR 0001), owned by no program, and imports
no program code. Invariants live in the layer that writes the data. `Registry._append` is the
only code path that appends to the index and extends the hash chain, and files are created with
exclusive create. A program that writes around the kernel produces a state that
`python -m lab verify` and `python -m lab integrity` reject.

**Programs.** Each research program is a module declared by `research/programs/<id>.json`
(`riza.program/1`), with ids `reliability`, `graphs`, `reasoning`, `architectures` and
`synthetic-data`. A manifest declares its domain string, status (`active` iff it owns an Active
project), its research question, what it owns (problems, projects, experiment families,
publications, repository paths) and its program-specific website routes. Experiment families own
their suffixed ids (`EXP-006` owns `EXP-006.loop1` and `EXP-006-replication-t3`). Shared site
routes (`/`, `/problems`, `/publications/[slug]`) belong to the kernel.

The `programs` check of `python -m lab integrity` (`lab/programs.py`) requires that:
every backlog problem and project is owned by exactly one program, the one whose domain it carries;
every registered experiment id belongs to exactly one family and every family has a run;
every publication is owned once and cites only its own program's experiments;
every summary's domain matches the owner of its experiment;
owned paths exist; routes have a `page.tsx`; and no two programs claim the same domain, path or route.

**Agents and site.** Agents (the scheduled ChatGPT agent, Claude Code sessions, CI) are clients
of the kernel. They write records only through `lab/` APIs and coordinate through git (ADR 0003).
The website is a read-only consumer of the exported bundle `website/public/data.json`. The
`bundle` integrity check verifies the bundle against its source records, and an architecture
fitness test (`tests/test_architecture.py`) rejects site code that reads the repository directly.

## Consequences
- Adding a program means adding a manifest and its problems. Adding an experiment family to
  the wrong program, or forgetting to claim it, fails CI.
- Manifests duplicate some facts already in records (domain strings, ids). The checks keep the
  two in agreement, but a rename touches both.
- One existing page, `website/app/research/useful-depth/page.tsx`, reads repository files at
  build time. It is listed as a named exception in the fitness test until its data moves into
  the bundle. The list can only shrink.
- Programs are not enable/disable units the way business modules are. Every program is always
  checked. A dormant program is `planned`, not removed.
