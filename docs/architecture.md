# Architecture
The Python core uses atomic file writes, typed data records, deterministic experiment functions and an explicit evidence vocabulary. No third-party dependencies are necessary for initial pilots. The static website consumes one data bundle and downloadable artifacts, with no secrets or API keys in the browser.

## Boundaries
arXiv is the only live metadata adapter initially. Curated sources have primary publisher links. New candidates are marked preprint, not silently promoted. The one-request discovery budget is 20 entries, 20s timeout, bounded response. The optional agent pool uses independent role prompts and JSON output validation. It has no tool or shell access. Each draft has references constrained to provided paper IDs. The default workflow runs without AI credentials. Provider failures are recorded rather than replaced with invented results.

Experiments are registered in code, seeded and unit-tested. Every result has environment, code hash, config and raw-run metadata. Journal includes SHA-256 checksums. Public bundles never contain optional agent drafts. Reviewer approval is external to code; the CLI gate rejects promoted labels without evidence records but cannot independently validate human review. Artifact manifests are not cryptographic attestations of scientific validity.

## ADR 001: File-based initial architecture
Static files permit transparent code review, cheap hosting, offline use, straightforward citations and zero database administration. If concurrent writers become necessary, migrate to transactional metadata storage with immutable object storage; do not silently overwrite reviewed run IDs.

## ADR 002: Bounded default compute
Run deterministic synthetic mechanism probes, not GPU training. Scale using isolated runners and resource budgets after protocol review; archive logs and configuration. No fabricated results if compute is unavailable.

## ADR 003: Human review of public claims
Scheduled CI generates evidence artifacts. A configurable PR workflow suggests updates; it does not merge or deploy automatically. Independent external execution is mandatory for replication claims.
