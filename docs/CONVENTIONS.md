# Conventions

This is the contract that agents and contributors build against. CI enforces most of it
(`python -m lab integrity`, `tests/test_architecture.py`). If you need to deviate, write an
ADR in `docs/adr/` first and change this file in the same PR. A deviation without an ADR is a
bug, even if CI passes.

Background: docs/architecture.md (layers), docs/registry.md, docs/research-artifacts.md,
docs/adr/. What is built and how well: docs/feature-status.md.

## 1. Layers

- **Kernel** = `lab/`. Standard library only (ADR 0001); `pyproject.toml` keeps
  `dependencies = []`. The kernel never imports program code (`experiments/`, `mathematical-proofs/`).
- **Programs** = everything domain-specific. Each belongs to exactly one manifest in
  `research/programs/<id>.json` (ADR 0005). Program code may import `lab`; heavy packages are
  pinned in `requirements-research.txt` and declared with `registry.run(..., packages=[...])`.
- **Agents** write records only through `lab/` APIs and coordinate only through git (ADR 0003).
  Treat other agents' records as claims to verify.
- **Website** reads data only through `website/public/data.json` via `website/lib/data.ts`.
  No `node:fs`, `process.cwd()` or other `@/public/*` imports in `website/app`, `components` or
  `lib`. Refresh the bundle with `python -m lab export` (records only) or `python -m lab run`.

## 2. Invariants live in the layer that writes the data

- Run files: written only by `lab.registry` (`registry.run(...)` or `Registry(root).run(...)`), with
  exclusive create, at `experiments/runs/<YYYY-MM-DD>/<id>-<sha256[:16]>.json`.
- `experiments/registry.jsonl`: appended only by `Registry._append`, which also extends
  `experiments/registry.chain.jsonl`. Never edit, delete, reorder or `cat >>` lines yourself. If
  lines were appended another way (a union merge, the daily workflow), review them and run
  `python -m lab chain sync`. It refuses if any existing link is broken.
- Exchange records: written with `lab.artifacts.write` (exclusive create). Revise by writing a new
  record whose `supersedes` names the old one.
- Publications: change state only through review records and `decision.json`, following
  `skills/editorial-review/SKILL.md`. Internal review is never called peer review.
- Corrections: append to `research/corrections.json` (`date`, `record`, `kind`, `summary`).
  A retraction uses `kind: "retraction"`. Earlier entries are never edited.

## 3. Identifiers and formats

| Thing | Format | Where |
|---|---|---|
| Open problem | `Q-nnn` | `research/open-problems/backlog.json` and `Q-nnn.md` |
| Project | `R-nnn` | `research/active/projects.json` |
| Experiment | `EXP-nnn`, with family suffixes `EXP-nnn.<tag>` or `EXP-nnn-<tag>` | registry |
| Program | lowercase slug (`reliability`) = file name | `research/programs/` |
| Publication | lowercase slug = folder name | `publications/<slug>/` |
| Exchange record | `[A-Za-z0-9][A-Za-z0-9._-]{0,79}` | `research/exchange/<date>/<kind>-<id>.json` |

- JSON: UTF-8, LF, 2-space indent, sorted keys for anything hashed (`lab.registry.canonical_bytes`).
- Timestamps: ISO 8601 UTC with `Z` (`2026-12-17T05:00:00Z`). Dates: `YYYY-MM-DD`.
- Domain strings are exactly those of the program manifests: `Recursive self-improvement`, `AI reliability`, `Graph learning`,
  `Reasoning`, `AI architectures`, `Synthetic data`.

## 4. The research lifecycle

Problems move `question -> hypothesis -> preregistered -> running -> result -> in-review ->
published -> retracted`, one step at a time (ADR 0004). The state is derived from your records,
so write the records that move it:

1. **Hypothesis and preregistration before running.** A study's `PREREGISTRATION.md` must name
   its problems and its date in the first 15 lines:
   ```
   - **Open problems:** Q-001, Q-002
   - **Registered:** 2026-12-16
   ```
   Commit it before the first run. Alternatively, write an exchange `Hypothesis` and
   `ExperimentProposal` with the problem id in `refs`.
2. **Runs** list in `open_problems` only the problems they actually test. Do not copy every
   problem that shares a source paper.
3. **Summaries** (`experiments/summaries/<ID>.json`) cite a registry-indexed artifact and list
   their `problems`.
4. **Publications** cite registry-indexed, non-failed runs as artifacts.

Check with `python -m lab lifecycle --history Q-001`. A skipped state fails CI. Historical
violations that cannot be fixed without editing immutable records go in
`research/lifecycle-waivers.json` with a reason, in a reviewed PR. A waiver that stops matching
fails CI, so the list can only shrink.

## 5. Programs

- New problem or project: add its id to its program's manifest in the same PR.
- New experiment family: claim it in exactly one manifest's `owns.experiments` before or with its first run.
- New program-specific page: add its route to the manifest. Shared pages belong to the kernel.
- A program is `active` iff it owns an `Active` project.

## 6. Evidence and claims

Use the lab vocabulary: Speculative, Hypothesis, Preliminary, Experimentally supported, Replicated,
Formally verified, Peer-reviewed. Replicated needs independent execution, Formally verified needs a
checked certificate, and Peer-reviewed needs an external publication record. Never claim an
experiment that did not run; failed runs are recorded and reported.

## 7. Exceptions

Named exception lists (`research/lifecycle-waivers.json`, `WEBSITE_BUNDLE_EXCEPTIONS` in
`tests/test_architecture.py`) exist so that known debt stays visible. Each entry needs a reason.
Entries are added only in reviewed PRs. The checks fail when an entry stops applying, so the
lists only shrink.

## 8. Before you open a PR

```sh
python -m unittest discover -s tests -v
python -m lab verify
python -m lab exchange validate
python -m lab review validate
python -m lab integrity
```

Branch `research/<topic>` or `infra/<topic>`, PR to `main`, and wait for the `test` check. Do not
merge your own unreviewed scientific claims. Update `docs/feature-status.md` when a feature
changes status, and `docs/HANDOFF.md` when you leave work for someone else.
