# Experiment registry

`lab/registry.py` is the one way experiments record what they did. It is standard-library
only, append-only and content-addressed. Every run, including runs that crash, produces:

1. an immutable record `experiments/runs/<YYYY-MM-DD>/<experiment_id>-<sha256[:16]>.json`, where
   the hash is the SHA-256 of the file's own bytes, and
2. one line in `experiments/registry.jsonl`:
   `{"id", "path", "sha256", "status", "commit", "created_at"}`.

`python -m lab verify` re-hashes every listed file and exits non-zero on a mismatch, a
missing file, a duplicate entry, a malformed line or a break in the index's hash chain
(below). CI runs it on every push and PR.

## Recording a run

```python
from lab import registry
from lab.registry import Dataset

with registry.run(
    "EXP-003",                                  # experiment id: [A-Za-z0-9][A-Za-z0-9._-]{0,63}
    hypothesis="R-001",                         # project/hypothesis id or exchange Hypothesis id
    open_problems=["Q-001", "Q-002"],
    sources=["guo2017"],                        # knowledge-base/papers.json ids
    config={"lr": 0.1, "epochs": 30},
    seeds=[11, 23, 37, 53, 71],
    datasets=[Dataset.from_file(path, "cifar10-c", "1.0")],   # or Dataset(name, version, sha256)
    packages=["torch", "numpy"],                # versions captured via importlib.metadata
) as run:
    for seed in run.seeds:
        nll = train_and_eval(seed)
        run.log_metric("nll", nll, seed=seed, split="test")
    run.set_uncertainty("nll", mean=..., ci95=[..., ...], n=5, method="BCa bootstrap over seeds")
    run.add_limitation("Single architecture (ResNet-18).")
    run.attach_result(full_result_dict)        # optional: your experiment's own payload
```

On exit the record is written and indexed. Rules:

| Situation | Status | Behaviour |
|---|---|---|
| Block finishes, no failures noted | `completed` | record + index line |
| Block finishes after `run.note_failure(...)` or `run.mark_partial(...)` | `partial` | record + index line |
| Exception escapes the block | `failed` | record (with exception type, message, traceback) + index line, then the exception is re-raised |
| Record is not JSON-serializable (e.g. NaN in `config`, an object in `result`) | `failed` | record written with offending values converted to strings, plus a `serialization` failure entry. Without an in-block exception a `ValueError` is raised after recording; with one, the original exception is re-raised unchanged, with a note |

Other agents: use `registry.run(...)` (repository root) for runs you intend to commit, or
`Registry(Path("./staging")).run(...)` to stage elsewhere and review before copying.

### API

| Call | Purpose |
|---|---|
| `registry.run(id, *, hypothesis, open_problems, sources, config, seeds, datasets, packages, title, day, memory)` | context manager yielding a `Run` |
| `Registry(root).run(...)` | same, rooted at another directory (staging, tests) |
| `run.log_metric(name, value, *, seed=None, split=None, step=None, **labels)` | raw observation; value must be a finite real |
| `run.set_uncertainty(name, **summary)` | interval or dispersion summary, with its method; values must be finite reals, ints, strings or None (or lists/dicts of those), else `ValueError` is raised inside the block and the run is recorded as `failed` |
| `run.note_failure(message, *, seed=None, kind="note")` | non-fatal failure; run becomes `partial` |
| `run.mark_partial(reason)` | explicit partial status |
| `run.add_limitation(text)` | limitation stored in the record |
| `run.attach_result(payload)` | store the experiment's full JSON-serialisable result |
| `run.config`, `run.seeds`, `run.sources`, ... | mutable until the block exits |
| `run.path`, `run.sha256`, `run.record` | available after the block exits |
| `Registry(root).verify()` / `.orphans()` / `.entries()` | integrity checks used by the CLI |

## What a record contains

`schema` (`riza.run/1`), `run_uuid`, `experiment_id`, `title`, `hypothesis`, `open_problems`, `sources`,
`git` (`commit`, `dirty`: tracked files differ from HEAD, ignoring the registry's own index and run files; sampled at entry to every `run()`),
`environment` (Python version and implementation, platform, machine, lab version, declared
package versions or `null` if not installed), `datasets` (name, version, sha256), `config`,
`seeds`, `metrics` (raw observations), `uncertainty`, `resources`, `status`, `failures`,
`limitations`, `started_at`, `finished_at` (UTC), and `result`.

`resources.wall_time_s` is measured with `time.perf_counter`. `resources.peak_memory_bytes`
comes from the cheapest reliable source, named in `peak_memory_source`:

- POSIX: `resource.getrusage(RUSAGE_SELF).ru_maxrss` (process-lifetime peak, so an upper bound for the run);
- Windows: `GetProcessMemoryInfo` peak working set via `ctypes` (also process lifetime);
- otherwise, or with `memory="tracemalloc"`: `tracemalloc` peak during the run. This counts
  Python heap allocations only and slows allocation-heavy code several-fold.

Run one experiment per process if you need a per-run RSS peak.

## Invariants

- Records are created with exclusive-create (`open(path, "xb")`); an existing file is never
  replaced, and a refused write appends no index line. Each record carries a random
  `run_uuid`, so repeating an identical run yields a second record rather than a collision.
- The index is append-only. Never edit or delete lines. Corrections are new runs; a
  superseded result is explained in the journal or an exchange `ResearchNote`.
- `experiments/registry.jsonl` uses `merge=union` in `.gitattributes`, so concurrent
  branches that each append lines merge without conflicts locally. GitHub's web merge does
  not apply custom merge drivers; rebase locally if the PR shows a conflict there.
- Records are serialised with sorted keys, two-space indent, UTF-8 and LF, and
  `.gitattributes` forces LF, so hashes match on every OS.

## Hash chain

Run files are content-addressed, but the index itself was only protected by review: a hand
edit to an old line (a status changed from `failed` to `completed`, a line deleted or moved)
would still parse and still point at a valid file. The sidecar
`experiments/registry.chain.jsonl` makes such edits detectable without rewriting a single
index line.

- **Genesis.** The first chain line is a `riza.registry-chain/1` genesis written once by
  `python -m lab chain init`. It anchors the first `n` index lines (29 on 2026-12-17) by
  `anchor_sha256`, the SHA-256 of their exact bytes including each LF. At genesis that is
  simply `sha256sum experiments/registry.jsonl`, so anyone can check it with standard tools.
  Its `chain` value is `sha256("riza.registry-chain/1|genesis|<n>|<anchor_sha256>")`.
- **Links.** Every later index line `n` (1-based) gets one link:
  `line_sha256 = sha256(line bytes without LF)`,
  `chain = sha256("<prev chain>|<n>|<line_sha256>")`. `lab/registry.py` writes the link right
  after the line, in `Registry._append`, the only code path that appends to the index.
- **Bypass stays visible.** `_append` extends the chain only if the chain already covered every
  earlier line. A line added any other way (an editor, `cat >>`, a union merge) is left
  unchained, and so is every line after it, until someone reviews it and runs
  `python -m lab chain sync`. `sync` first verifies every existing link and refuses if any
  fails, so it can extend the chain but never rewrite it.
- **Verification.** `python -m lab verify` (and the `registry` check of `python -m lab integrity`)
  recomputes the genesis anchor and every link from the index bytes and reports the first
  divergence: an edited, removed, reordered or unchained line, or a tampered chain file.
  `python -m lab chain status` prints the current head.
- **Fresh registries.** A registry that starts empty (a staging directory, a test) gets an
  empty genesis (`n: 0`) on its first append, so staged runs are chained from line 1.

Concurrent branches. The index merges with `merge=union`; the chain file does not, so two
branches that both appended runs produce a conflict in `registry.chain.jsonl`. Resolve it by
rebasing onto `main`, keeping `main`'s chain file unchanged, then running
`python -m lab chain sync` to chain your branch's lines after `main`'s, and commit. If a merge
put your lines before lines `main` had already chained, `verify` reports the reordering;
rebase rather than merge. The daily research workflow appends staged lines with `cat >>`
and then runs `chain sync` in the PR it opens, so a human reviews those links too.

What it does and does not prove. The chain is tamper-evident, not tamper-proof: someone
who rewrites the index and regenerates the whole chain file produces a consistent pair. That
rewrite shows up as a non-append diff to `registry.chain.jsonl` in review, and it changes the
head. To pin a state, quote the head (`python -m lab chain status`) in a PR, handoff or
release note; any later rewrite of the history before that point changes it. Like the run
hashes, the chain proves integrity of the recorded bytes, not who wrote them or whether the
science is right.

## Legacy runs

The four 2026-12-16 runs predate the registry. They are indexed with
`Registry.register_existing` (no rewrite of their bytes), `status: completed`,
`commit: "unknown"` and an extra `note` field. Their file names hash the result payload, not
the file bytes, so `verify` skips the name check for entries carrying a `note`.

## Pipeline

`python -m lab run` executes EXP-001 and EXP-002 through `registry.run`. The result payload,
`website/data.json` schema and `artifact_manifest` entries (`path`, `sha256`) are unchanged;
the artifact file is now the registry record, with the result under `result`. Staged runs
(`--output ./ci-output`) keep their own registry, checked with
`python -m lab verify --root ./ci-output`.
