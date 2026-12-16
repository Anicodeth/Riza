# Architecture
The Python core uses atomic file writes, typed data records, deterministic experiment functions and an explicit evidence vocabulary. No third-party dependencies are necessary for initial pilots. The static website consumes one data bundle and downloadable artifacts, with no secrets or API keys in the browser.

## Boundaries
arXiv is the only live metadata adapter initially. Curated sources have primary publisher links. New candidates are marked preprint, not silently promoted. The one-request discovery budget is 20 entries, 20s timeout, bounded response. The optional agent pool uses independent role prompts and JSON output validation, through either a chat-completions-compatible endpoint or the Anthropic Messages API (`LAB_LLM_PROVIDER`). It has no tool or shell access. Each draft has references constrained to provided paper IDs. The default workflow runs without AI credentials. Provider failures are recorded rather than replaced with invented results.

Experiments are registered in code, seeded and unit-tested, and every run (including failed runs) is recorded by the append-only, content-addressed registry (`lab/registry.py`, docs/registry.md) with environment, commit, dirty-tree flag, datasets, config, seeds, raw metrics, uncertainty and resources. `python -m lab verify` re-hashes all indexed artifacts. Journal includes SHA-256 checksums. Public bundles never contain optional agent drafts. Reviewer approval is external to code; the CLI gate rejects promoted labels without evidence records but cannot independently validate human review. Artifact manifests are not cryptographic attestations of scientific validity.

## Components
- `lab/registry.py`: experiment run records and `experiments/registry.jsonl` (docs/registry.md).
- `lab/artifacts.py`: typed agent exchange records under `research/exchange/` (docs/research-artifacts.md).
- `lab/agents.py`: bounded, draft-only model adapters (openai-compatible, anthropic).
- `skills/`: versioned research procedures; changes are evaluated per skills/EVALUATION.md.

Numbered decision records live in docs/adr/ (0001 dependency-free core, 0002 content-addressed artifacts, 0003 git as coordination bus). The three inline decisions below predate that directory.

## Inline decision 1: File-based initial architecture
Static files permit transparent code review, cheap hosting, offline use, straightforward citations and zero database administration. If concurrent writers become necessary, migrate to transactional metadata storage with immutable object storage; do not silently overwrite reviewed run IDs.

## Inline decision 2: Bounded default compute
Run deterministic synthetic mechanism probes, not GPU training. Scale using isolated runners and resource budgets after protocol review; archive logs and configuration. No fabricated results if compute is unavailable.

## Inline decision 3: Human review of public claims
Scheduled CI generates evidence artifacts. A configurable PR workflow suggests updates; it does not merge or deploy automatically. Independent external execution is mandatory for replication claims.
