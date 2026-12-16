# numerical/ — EXP-006 and identity checks

| File | Needs | Purpose |
|---|---|---|
| `usefuldepth.py` | stdlib (top half); numpy+scipy (bottom half, lazy) | Theorem A (`master_J`, `exact_J_curve`, `general_J_curve`), Theorem B (`node_exact_accuracy`), Prop. D (`closed_form_Lstar`), mean-field heuristic, CSBM sampler, exact-rational helpers |
| `verify_identities.py` | stdlib only | Exact `Fraction` checks of Lemma 1, Theorem A, Prop. C(i), Cor. A1(a); 60-digit `decimal` check of Prop. D |
| `planetoid_loader.py` | numpy, scipy | Loads the raw Planetoid pickles via a **restricted unpickler** (allow-list of numpy/scipy/collections constructors; anything else raises) and records file SHA-256s |
| `exp006.py` | numpy, scipy, torch (CPU) | Runs the CSBM Monte Carlo grid, the counterexample cells and the Planetoid SGC sweep; writes the immutable artifact |

## Reproduce

```sh
# from the worktree root
python mathematical-proofs/useful-depth/numerical/verify_identities.py
mkdir -p data-cache/planetoid   # gitignored
for d in cora citeseer pubmed; do for s in x y tx ty allx ally graph test.index; do
  curl -sSL -o data-cache/planetoid/ind.$d.$s https://github.com/kimiyoung/planetoid/raw/master/data/ind.$d.$s; done; done
# commit first so the registry records git.dirty = false
"E:/Work Projects/riza-venv/Scripts/python" mathematical-proofs/useful-depth/numerical/exp006.py --planetoid data-cache/planetoid
python -m lab verify
```

The experiment runs inside `lab.registry` (AGENTS.md "Recording experiments"). It writes `experiments/runs/<day>/EXP-006-<sha256[:16]>.json` (the hash is of the record's own bytes) and appends a line to `experiments/registry.jsonl`, also when the run fails. The payload is under `result`. For a smoke run, use `--quick --registry-root <staging dir>`; it is not evidence. torch uses 2 threads, and the full run took 36–49 minutes on a shared CPU.

Artifacts:
* **Current:** `EXP-006-98fa1d125915d00a.json` (registry record, cluster-by-graph SE, graph-bootstrap MAE CIs, complete best-fixed-readout search for Theorem B).
* **Superseded and kept:** `EXP-006-8b691fd437fcde2b.json` (Theorem B readout search limited to quantiles of the node means, no constant classifiers).
* **Superseded and kept:** `EXP-006-cd8f0766075662a1.json`. It was written outside the registry, and its code hashes were computed over CRLF working-copy bytes that match the CRLF rendering of the first committed files (ADVERSARIAL_REVIEW §B.13, §D).

Seeds: a master numpy seed of 20261216 drives all CSBM graphs, feature draws and train/test splits. The re-run preserves the superseded run's RNG stream. Bootstrap CIs use a separate per-cell generator. Planetoid random splits use seeds 1000–1004, and torch uses seed 0. Planetoid file hashes are recorded as registry datasets.
