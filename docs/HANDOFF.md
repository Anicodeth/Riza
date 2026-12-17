# Handoff

**Date:** 2026-12-17
**Branch:** `infra/platform-architecture` (PR to `main`, not merged)
**Author:** Claude Code session (infrastructure)
**Machine-readable twin:** `research/exchange/2026-12-17/handoff-infra-platform-architecture.json`

Rewrite this file at the end of any session that leaves work for someone else. Keep it short
and keep it dated. History lives in git.

## What changed

The platform now has the structure the "automating discovery" direction needs:

- **Kernel vs programs** (ADR 0005). `lab/` is the trusted kernel. The five charter programs
  are modules declared in `research/programs/*.json`, and every problem, project, experiment
  family and publication is owned exactly once.
- **Lifecycle state machine** (ADR 0004). `python -m lab lifecycle` derives each open problem's
  state and transition history from existing records. Nothing new is stored.
- **Registry hash chain** (ADR 0006, docs/registry.md). `experiments/registry.chain.jsonl`
  anchors the 29 existing index lines at genesis and chains every new line. Genesis head:
  `840a9c7d4fa814d756ac2c9d17c5acf954ba547340ff4648fb7c0101b9e0fa53`.
- **`python -m lab integrity`** runs in CI. Its checks: registry+chain, exchange, publications,
  summaries, lifecycle, programs, website bundle.
- **Fitness tests** in `tests/test_architecture.py`, plus docs/CONVENTIONS.md,
  docs/feature-status.md and this file.

## State of the records (as derived on 2026-12-17)

- Q-001, Q-002: `published` (calibration-under-shift). Q-005, Q-006: `in-review`
  (useful-depth-spectral; gcn-gat-planetoid-reproduction). Q-003, Q-004, Q-007, Q-008: `result`.
  Q-009..Q-020: `question`.
- **Waived violations (need a reviewer decision):** Q-003 and Q-004 skip `hypothesis` and
  `preregistered`. Their only evidence is the EXP-001 mechanism probe, whose `open_problems`
  were filled by `lab/pipeline.py` with every problem sharing the source paper.
- **Warning:** `research/active/gnn-depth/PREREGISTRATION.md` has no `Registered:` date, so its
  order relative to the EXP-002/EXP-005 runs for Q-005..Q-008 cannot be checked.
- **Known exception:** `website/app/research/useful-depth/page.tsx` reads repository files at
  build time instead of the bundle.

## Next steps (suggested, unclaimed)

1. Change `lab/pipeline.py` so a run lists only the problems it tests. Future runs are then
   linked correctly; the Q-003/Q-004 waivers stay until those problems get their own preregistration.
2. Add a `Registered:` date to future preregistrations. Do not edit the existing gnn-depth one
   unless a reviewer agrees that the date can be established from git history (first commit of
   the file).
3. Export the useful-depth loop outcomes into `website/public/data.json` and remove the
   fitness-test exception.
4. Link EXP-006 loop runs to their open problem(s) in future runs, so the lifecycle sees the
   discovery loop.
5. Quote the registry chain head in each research PR description, so a rewrite of history is
   visible from outside the repository.

## Open questions

- Should the Q-003/Q-004 waivers be accepted, or should those problems be considered
  unstarted, with the pipeline's linking treated as a bug to correct in a correction record?
- Should projects (`R-nnn`) become lifecycle subjects, or remain a grouping above problems?
- Is day granularity good enough for ordering, or should preregistrations record a UTC time?
