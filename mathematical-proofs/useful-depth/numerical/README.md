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
"E:/Work Projects/riza-venv/Scripts/python" mathematical-proofs/useful-depth/numerical/exp006.py --out experiments/runs --planetoid data-cache/planetoid
```

The artifact name is `experiments/runs/<day>/EXP-006-<sha16>.json`, where sha16 = sha256 of the sorted-key JSON (the `lab/pipeline.py` convention). `--quick` writes `EXP-006-quick-*` files, which are smoke tests and not evidence. torch is used with 2 threads. The full run takes about 25 minutes on CPU.

Code hashes in `EXP-006-cd8f0766075662a1.json` were computed over CRLF working-copy bytes. They match the CRLF rendering of the first committed `exp006.py`/`usefuldepth.py` (see ADVERSARIAL_REVIEW §B.13). Later runs hash LF-normalized bytes. `usefuldepth.py` was refactored after the run (the `node_moments` helper was extracted, with no behavioural change; covered by `test_node_moments_match_monte_carlo`).

Seeds: a master numpy seed of 20261216 drives all CSBM graphs, feature draws and train/test splits. Planetoid random splits use seeds 1000–1004, and torch uses seed 0. File hashes of the downloaded Planetoid data are recorded in the artifact.
