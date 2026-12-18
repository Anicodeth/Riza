# Architecture

Riza automates parts of the research loop: question, hypothesis, preregistration, run, result,
review, publication. Each investigation opens the next. The platform has four layers. The
rules that bind them are in docs/CONVENTIONS.md. What works today, with evidence, is in
docs/feature-status.md.

## Layers

```mermaid
flowchart TB
  subgraph Agents["Agents (clients; coordinate only through git, ADR 0003)"]
    GPT["ChatGPT agent<br/>05:00 / 17:00 UTC"]
    CC["Claude Code sessions"]
    CI["CI and daily research workflow"]
    HUM["Human reviewers"]
  end
  subgraph Programs["Research programs (modules, ADR 0005): research/programs/{id}.json"]
    REL["reliability<br/>Q-001..004, R-001, EXP-001, EXP-004"]
    GRA["graphs<br/>Q-005..008, R-002, EXP-002/003/005/006"]
    REA["reasoning (planned)"]
    ARC["architectures (planned)"]
    SYN["synthetic-data (planned)"]
  end
  subgraph Kernel["Trusted kernel: lab/ (stdlib only, ADR 0001)"]
    REG["registry + hash chain<br/>ADR 0002, 0006"]
    EXC["exchange records<br/>ADR 0003"]
    REV["review gate"]
    LIF["lifecycle state machine<br/>ADR 0004"]
    PRG["program manifests"]
    INT["integrity suite<br/>python -m lab integrity"]
    EXP["exporter<br/>python -m lab export / run"]
  end
  subgraph Records["Records in git (append-only where it matters)"]
    R1["experiments/registry.jsonl + runs/ + registry.chain.jsonl"]
    R2["research/: backlog, projects, preregistrations, exchange, programs, waivers"]
    R3["publications/{slug}/: meta, manuscript, reviews, decision"]
  end
  SITE["Website (Next.js): reads only website/public/data.json"]

  Agents -->|"write only via lab/ APIs, PRs to main"| Kernel
  Programs -->|"experiments call registry.run(...)"| Kernel
  Kernel -->|"exclusive-create files, chained appends"| Records
  INT -->|"reads and checks"| Records
  EXP -->|"website/public/data.json"| SITE
```

Text version, top to bottom:

1. **Agents** (ChatGPT agent, Claude Code, CI, humans) are untrusted clients. They change the
   lab only by committing records produced through `lab/` and opening PRs. Their messages are
   exchange records, not instructions.
2. **Programs** are modules: one manifest per research program declares the problems,
   projects, experiment families, publications, paths and routes it owns. Program code
   (`experiments/<topic>/`, `mathematical-proofs/`) depends on the kernel, never the reverse.
3. **Kernel** (`lab/`) is small, standard-library only and owned by no program. It holds the
   invariants in the layer that writes the data: exclusive-create run files, the only append
   path to the registry index, and a hash chain that exposes lines written around it.
4. **Records** in git are the single source of truth. The lifecycle state of a problem is
   derived from them, never stored.
5. **Site** reads the exported bundle only. The `bundle` integrity check holds it to its records.

`python -m lab integrity` runs in CI and checks the records against each other: registry and
chain, exchange, publications, summaries, lifecycle, programs and bundle.
`tests/test_architecture.py` holds the fitness tests that keep the layers apart.
The Python core uses atomic file writes, typed data records, deterministic experiment functions and an explicit evidence vocabulary. No third-party dependencies are necessary for initial pilots. The static website consumes one data bundle and downloadable artifacts, with no secrets or API keys in the browser.

## Boundaries
arXiv is the only live metadata adapter initially. Curated sources have primary publisher links. New candidates are marked preprint, not silently promoted. The one-request discovery budget is 20 entries, 20s timeout, bounded response. The optional agent pool uses independent role prompts and JSON output validation, through either a chat-completions-compatible endpoint or the Anthropic Messages API (`LAB_LLM_PROVIDER`). It has no tool or shell access. Each draft has references constrained to provided paper IDs. The default workflow runs without AI credentials. Provider failures are recorded rather than replaced with invented results.

Experiments are registered in code, seeded and unit-tested, and every run (including failed runs) is recorded by the append-only, content-addressed registry (`lab/registry.py`, docs/registry.md) with environment, commit, dirty-tree flag, datasets, config, seeds, raw metrics, uncertainty and resources. `python -m lab verify` re-hashes all indexed artifacts. Journal includes SHA-256 checksums. Public bundles never contain optional agent drafts. Reviewer approval is external to code; the CLI gate rejects promoted labels without evidence records but cannot independently validate human review. Artifact manifests are not cryptographic attestations of scientific validity.

## Components
- `lab/registry.py`: experiment run records, `experiments/registry.jsonl` and its hash chain `experiments/registry.chain.jsonl` (docs/registry.md).
- `lab/artifacts.py`: typed agent exchange records under `research/exchange/` (docs/research-artifacts.md).
- `lab/review.py`: the internal review gate for `publications/` (skills/editorial-review/SKILL.md).
- `lab/lifecycle.py`: the research lifecycle derived from records, with its transition table (ADR 0004).
- `lab/programs.py`: research program manifests in `research/programs/` (ADR 0005).
- `lab/integrity.py`: `python -m lab integrity`, every cross-record check in one command.
- `lab/pipeline.py`, `lab/publish.py`: bounded research cycle and the public bundle export.
- `lab/agents.py`: bounded, draft-only model adapters (openai-compatible, anthropic).
- `skills/`: versioned research procedures; changes are evaluated per skills/EVALUATION.md.

Numbered decision records live in docs/adr/ (0001 dependency-free core, 0002 content-addressed artifacts, 0003 git as coordination bus, 0004 lifecycle state machine, 0005 kernel and research programs, 0006 registry hash chain). The three inline decisions below predate that directory.

## Inline decision 1: File-based initial architecture
Static files permit transparent code review, cheap hosting, offline use, straightforward citations and zero database administration. If concurrent writers become necessary, migrate to transactional metadata storage with immutable object storage; do not silently overwrite reviewed run IDs.

## Inline decision 2: Bounded default compute
Run deterministic synthetic mechanism probes, not GPU training. Scale using isolated runners and resource budgets after protocol review; archive logs and configuration. No fabricated results if compute is unavailable.

## Inline decision 3: Human review of public claims
Scheduled CI generates evidence artifacts. A configurable PR workflow suggests updates; it does not merge or deploy automatically. Independent external execution is mandatory for replication claims.
