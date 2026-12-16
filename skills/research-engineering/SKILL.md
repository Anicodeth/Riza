---
name: research-engineering
description: Turn an approved experiment protocol into typed, tested, reproducible research code whose every run is recorded in the experiment registry; use before any experiment code is merged.
version: 1.0.0
---
# Research Engineering

## Objective
Produce maintainable research code that executes a reviewed protocol exactly, fails loudly on invalid input, and leaves an auditable, content-addressed record of every run, whether it completed, partially completed or failed. Success means a stranger can re-run the experiment from the commit and the registry record alone and obtain the same raw metrics.

## Inputs
- An approved protocol (ExperimentProposal artifact or GitHub issue) with hypothesis, splits, baselines, metrics, seeds and falsification criterion.
- Lab architecture constraints: stdlib-only core in `lab/` (Python 3.11+); heavy dependencies only under `experiments/<topic>/`, pinned in `requirements-research.txt`.
- Existing interfaces: `lab/registry.py`, `lab/io.py` (`write_json`, `sha256`), `lab/models.py` (`Claim`, `Paper` evidence gates), `lab/artifacts.py`.

## Outputs
- Typed, documented code with unit tests in `tests/test_*.py`.
- Registry records under `experiments/runs/<date>/<id>-<sha16>.json`, each with one line appended to `experiments/registry.jsonl`.
- A PR whose description gives the exact reproduction command, seeds and artifact sha256 values.

## Method
1. Type and validate boundaries. Use frozen dataclasses or explicit validators for every record crossing a module or file boundary. Reject unknown fields, NaN/inf metrics and non-HTTPS sources. Parse, never trust, external content (papers, model output, downloaded data).
2. Keep the core dependency-free. If a capability needs numpy or torch, place it in `experiments/<topic>/` and declare the packages to the registry (`packages=["torch", "numpy"]`) so their versions are captured through `importlib.metadata`.
3. Make experiments pure functions of (config, seed, data). No global RNG: build `random.Random(seed)` (or a framework generator) per seed and pass it down. No wall-clock or environment-dependent branches inside the measured computation.
4. Isolate runners. Wrap every execution in the registry context manager:

   ```python
   from lab import registry
   with registry.run("EXP-001", hypothesis="...", sources=["guo2017"],
                     config=cfg, seeds=[11, 23, 37, 53, 71], datasets=[...]) as run:
       for seed in run.seeds:
           m = evaluate(cfg, seed)
           run.log_metric("nll", m["nll"], seed=seed, split="test")
   ```

   An exception inside the block is recorded with status `failed` and re-raised. `run.note_failure(...)` records a non-fatal failure and marks the run `partial`.
5. Record code hash and configuration. The registry captures git commit and the dirty-tree flag; a result produced from a dirty tree is never final evidence.
6. Test research failure modes, not only code paths:
   - leakage: assert train/validation/test index sets are disjoint and tuning code never receives test data;
   - determinism: run twice with the same seed and assert identical output (as `test_graph` does for EXP-002);
   - metric correctness: hand-computable fixtures (`metrics([(0,1),(0,0)],1)` gives NLL = ln 2, Brier = 0.25);
   - manifest integrity: every artifact path in a bundle re-hashes to its recorded sha256 and `python -m lab verify` exits 0.
7. Never overwrite history. Artifacts are append-only; a correction is a new run plus a ResearchNote or ReviewFinding explaining the supersession.
8. Keep secrets in the environment only (`.env` is gitignored). Never log keys or prompts containing credentials.

## Tools and references
- `python -m unittest discover -s tests -v`, `python -m lab run --output ./ci-output`, `python -m lab verify`.
- `lab/registry.py`, `lab/io.py`, `lab/models.py`, `docs/registry.md`, `docs/adr/`.
- Python `dataclasses`, `typing`, `hashlib`, `tracemalloc`, `resource` (POSIX), `importlib.metadata`.
- Sculley et al., "Hidden Technical Debt in Machine Learning Systems", NeurIPS 2015.

## Example
Extending EXP-001 (R-001, guo2017) from synthetic logits to a trained classifier: the new code lives in `experiments/calibration/`, pins torch and numpy, declares them through `registry.run(..., packages=["torch", "numpy"])`, records the dataset name, version and sha256 of the split file, logs per-seed NLL, ECE and Brier for validation and test separately, and ships a test asserting that the temperature is fitted on validation indices only.

## Evaluation criteria
- 100% of new experiment entry points execute inside `registry.run`; `python -m lab verify` exits 0 on the PR branch.
- At least 1 determinism test and 1 leakage test per new experiment module; the CI `test` job passes.
- Re-running the documented command at the recorded commit reproduces every logged metric exactly on CPU, or within a tolerance declared in advance where GPU nondeterminism is documented.
- 0 third-party imports under `lab/` (checked in review with `grep -rn "^import\|^from" lab/`).
- 0 secrets or private drafts in the diff (PR template checklist item).

## Known failure modes
- Hidden global state (module-level RNG, cached datasets) that makes results order-dependent.
- Tuning on test data through a shared helper; caught only by explicit leakage tests.
- GPU reduction-order nondeterminism reported as exact reproducibility.
- Untested changes merged because the experiment "ran fine"; reject them.
- Results produced from uncommitted code, so the recorded commit does not reproduce them.
- Secret leakage through logs, exception messages or a committed `.env`.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added registry usage, leakage/determinism/manifest tests, stdlib-core rule and measurable criteria.
