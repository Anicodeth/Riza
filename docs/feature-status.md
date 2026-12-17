# Feature status

What the platform does today, and how we know. Status vocabulary:

- **tested**: implemented, covered by tests that run in CI, and used on the real records.
- **partial**: works, but with a named gap: some path untested in CI, a heuristic, or a known exception.
- **prototype**: runs and has produced records, but its interface or rules are still moving, or CI does not exercise it.
- **planned**: designed or promised in docs; no working code yet.

Evidence cites tests (`tests/<file>::<test>`), commands, or records. Last reviewed: 2026-12-17
(branch `infra/platform-architecture`). CI = `.github/workflows/ci.yml` job `test` (Python 3.12,
no torch/numpy, so the 39 research-extra tests are skipped there).

## Kernel (`lab/`)

| Feature | Status | Evidence | Limits |
|---|---|---|---|
| Content-addressed run registry | tested | `tests/test_registry.py` (18 tests); `python -m lab verify` in CI; 29 indexed runs verify | Pre-registry runs (4) and EXP-006's first run carry a `note` and skip the file-name check |
| Registry hash chain | tested | `tests/test_registry_chain.py` (edit, reorder, truncation, bypass, sync refusal, genesis anchor); genesis anchors 29 lines, head `840a9c7d…fa53` | Tamper-evident, not tamper-proof: a consistent rewrite of both files is caught only by review or an externally quoted head; heads are not signed |
| Exchange records | tested | `tests/test_exchange.py`; `python -m lab exchange validate` in CI | Only handoff records exist so far; no Hypothesis, ExperimentProposal or ReviewFinding has been written |
| Internal review gate | tested | `tests/test_review.py`; `python -m lab review validate` in CI; 3 publications validate | Proves the records follow the rules, not that reviewers actually checked what they claim |
| Lifecycle state machine | partial | `tests/test_lifecycle.py` (19 tests); `python -m lab lifecycle`; integrity check passes with 2 waivers | Day-granularity ordering (EXP-001 vs the Q-001 preregistration passes only for that reason); the gnn-depth preregistration is undated; links depend on explicit `Q-nnn` ids; `running` is visible only through failed runs |
| Retraction state | partial | Derived from `research/corrections.json` `kind: retraction`; unit-tested in `tests/test_lifecycle.py::DeriveTests::test_retraction_only_from_published` | No retraction exists yet, so the path has never run on real records |
| Lifecycle for projects (R-nnn) and in-study hypotheses (H1..H5) | planned | ADR 0004, Consequences | Only open problems are lifecycle subjects |
| Program manifests | tested | `tests/test_programs.py`; 5 manifests in `research/programs/` validate in the `programs` integrity check | Manifests duplicate ids and domain strings from records; renames touch both |
| Integrity suite | tested | `tests/test_integrity.py`; `python -m lab integrity` runs in CI (7 checks) | Checks what records say about each other, not whether the science is right |
| Website bundle consistency | tested | `tests/test_integrity.py::BundleCheckTests`; `bundle` integrity check | Compares bundle sections to their sources; papers and journal are not re-derived (they include discovery history) |
| Architecture fitness tests | tested | `tests/test_architecture.py` (stdlib-only core, no program imports, single registry writer, site reads only the bundle, ADR numbering) | The single-writer test is a line-level pattern scan, not data-flow analysis |
| Website reads only the exported bundle | partial | `tests/test_architecture.py::WebsiteBoundaryTests` | `website/app/research/useful-depth/page.tsx` reads `mathematical-proofs/useful-depth/loop/outcomes` and the registry at build time (named exception) |
| Offline research cycle (`python -m lab run`) | tested | `tests/test_core.py::test_offline_pipeline`; CI runs it into `./ci-output` and verifies it | Mechanism probes on synthetic data only |
| Run-to-problem linking in the pipeline | partial | `lab/pipeline.py::run_registered` | Links every problem that shares the source paper, which produced the Q-003/Q-004 lifecycle waivers |
| Live arXiv discovery | prototype | `tests/test_core.py::test_parser`, `test_offline_fallback`; `--live` in the daily workflow | Metadata only; network path not exercised in CI |
| Model-assisted drafts (`--llm`) | prototype | `tests/test_providers.py` with fake transports | Drafts are private and never reach the bundle; no live provider call in CI |

## Programs

| Feature | Status | Evidence | Limits |
|---|---|---|---|
| reliability: trained CIFAR-10 calibration study (EXP-004) | partial | Registry runs `EXP-004-98ac…`, `-9046…`, `-91e4…` (partial); publication `calibration-under-shift` published after 2 internal rounds | `tests/test_calibration_trained.py` needs torch and is skipped in CI; internal review only; evidence status Preliminary |
| graphs: GCN/GAT Planetoid reproduction (EXP-003) | partial | Runs `EXP-003-*` (partial); publication `gcn-gat-planetoid-reproduction` in review with no review round yet | `tests/test_gnn.py` skipped in CI |
| graphs: depth and collapse (EXP-005) | partial | Runs `EXP-005-*`; summary `EXP-005.json` | Preregistration undated; tests skipped in CI |
| graphs: useful-depth theory and discovery loop (EXP-006) | prototype | `mathematical-proofs/useful-depth/loop/` proposals and outcomes; runs `EXP-006.loop1-4` (loop1 failed); `tests/test_useful_depth.py` (numeric tests skipped in CI) | Loop runs are not linked to open problems (`open_problems: []`), so the lifecycle does not see them; manuscript in review with 2 major-revision recommendations |
| reasoning, architectures, synthetic-data | planned | Manifests with problems Q-009..Q-020 and projects R-003..R-005; all problems in state `question` | No experiments yet |

## Coordination

| Feature | Status | Evidence | Limits |
|---|---|---|---|
| Git as coordination bus, handoff records | partial | ADR 0003; `research/exchange/` handoffs; docs/HANDOFF.md | Claiming issues and labels is a convention, not checked by CI |
| Automated daily evidence PR | prototype | `.github/workflows/research.yml` `propose-update` (off unless `LAB_OPEN_REVIEW_PR=true`) | Appends with `cat >>` then `lab chain sync`; not exercised since the chain landed |
