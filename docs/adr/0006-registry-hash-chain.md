# ADR 0006: A sidecar hash chain over the registry index

Status: proposed (2026-12-17)

## Context
ADR 0002 made run files content-addressed and the index `experiments/registry.jsonl`
append-only by convention. A hand edit to an existing index line (a `failed` status flipped to
`completed`, a line removed or reordered) still parsed, still pointed at a valid file and passed
`python -m lab verify`. Only review stood in the way. CLAUDE.md forbids editing the index, so
any protection has to be added without rewriting the existing 29 lines.

## Decision
Keep the index format unchanged and add `experiments/registry.chain.jsonl`. Its genesis line
anchors the existing lines by the SHA-256 of their bytes. Each later index line `n` gets a link
`chain = sha256(prev | n | sha256(line))`. `Registry._append` writes the link right after the
line, and only if the chain already covered every earlier line, so lines appended around the
kernel stay visibly unchained. `python -m lab chain sync` chains such lines after review, and
only when every existing link verifies. `python -m lab verify` checks the chain. The chain file
is not union-merged: concurrent appends conflict and are resolved by rebasing, keeping `main`'s
chain and running `chain sync`. docs/registry.md has the full procedure.

## Consequences
- Editing, deleting or reordering an index line, or appending one outside `lab.registry`, fails CI.
- The chain is tamper-evident, not tamper-proof: someone who rewrites both files consistently
  defeats it. That rewrite is a non-append diff in review and changes the head, which can be
  quoted in PRs and handoffs as an external anchor. Signing heads is future work.
- Concurrent branches that both record runs need a rebase plus `chain sync`. That is one step
  more than the union merge needed before.
- Staging registries (`--output ./staging`) start with an empty genesis, so they are chained
  from their first line.
