# ADR 0002: Content-addressed, append-only run artifacts

Status: accepted (2026-12-16)

## Context
Scientific claims cite run outputs. If a run file can be silently rewritten, a cited result
can change after review. Before this decision, the pipeline named files by a hash of the
result payload and wrote them with replace semantics; failed runs left no trace; there was
no index to check integrity against.

## Decision
Every run is written by `lab/registry.py` as
`experiments/runs/<date>/<id>-<sha256(file bytes)[:16]>.json` with exclusive create, and
indexed by one appended line in `experiments/registry.jsonl` (id, path, sha256, status,
commit, created_at). Failed and partial runs are recorded with their status. Serialisation is
canonical (sorted keys, UTF-8, LF; `.gitattributes` forces LF). `python -m lab verify` re-hashes
every indexed file and runs in CI. Pre-registry files are indexed without rewriting them.

## Consequences
- Any edit to a recorded artifact fails CI; corrections are new runs, never rewrites.
- Re-running produces new files (each record has a random `run_uuid`), so the runs directory grows; this is intended, since repeated runs are evidence of variance or of non-determinism.
- Hashes prove integrity, not scientific validity or who produced a file; they are not signatures.
- Concurrent appends to the index merge with `merge=union` locally; GitHub's merge UI may still ask for a rebase.
