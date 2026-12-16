# Riza Open Research Lab

A reproducible open-source AI laboratory for ambitious, evidence-led investigations. Riza is the laboratory name. Scientific publication claims remain subject to maintainer review.

## Shared repository
Public repository: https://github.com/Anicodeth/Riza. Existing public platform: https://frontier-open-research-lab.vercel.app/

## Start
Python 3.11+ and Git. No dependencies or API key are required for the offline mechanism probes.

```sh
python -m unittest discover -s tests -v
python -m lab run
python -m http.server 8080 --directory website
```

Open http://localhost:8080. The dashboard uses the generated research bundle; search papers, inspect investigations, compare actual experiment results, and download reproducibility JSON.

```sh
python -m lab run --live                 # bounded arXiv metadata discovery
python -m lab run --live --llm            # also run independently generated agent drafts
python -m lab run --output ./staging     # isolated run output
```

For the optional swarm, export LAB_LLM_ENDPOINT (a chat-completions-compatible HTTPS URL), LAB_LLM_MODEL and LAB_LLM_API_KEY. See .env.example. Use a provider account with appropriate limits. Six independent calls, three concurrent workers, at most 1,000 generated tokens each per cycle. The endpoint and model are user-configured; no paid usage is enabled by default. Drafts are excluded from public exports and ignored by Git. Model output is never executed.

## Research status

Two CPU mechanism probes were run on synthetic data. They are **preliminary**, not paper-level replications or validated original discoveries. Five initial projects, twenty open research questions, and a curated source catalog seed the lab. The initial catalog is deliberately smaller than the 50-paper roadmap; source verification is more valuable than a manufactured ranking. Recent arXiv candidates remain preprints until independently verified.

## Operating model

- Daily scheduled runner: .github/workflows/research.yml; 05:00 UTC (08:00 Addis Ababa). Uploads evidence artifacts; optionally proposes a review PR if explicitly enabled. Never auto-publishes claims.
- Contributions: see CONTRIBUTING.md, AGENTS.md, CLAUDE.md, and research/open-problems.
- Research skills: skills/ includes versioned workflows with required checks.
- Frontend: dependency-free, static website/ for public deployment (e.g. GitHub Pages or Vercel). Rebuild data with python -m lab run and deploy only reviewed content.
- Publication: manuscripts, technical reports and verified data; see papers/.

## Evidence levels

Speculation, hypothesis, preliminary, experimentally supported, independently replicated, formally verified and externally peer-reviewed are distinct statuses. AI agent agreement never constitutes replication or peer review.

## Architecture

Source adapters → validated catalog → independent role consultations → registered experiment runners → raw artifacts and checksums → journal → public static research bundle. Untrusted source text and LLM output never get shell access. See docs/architecture.md.

Code: MIT; original research text and generated synthetic data may be reused under CC BY 4.0. Papers and third-party datasets retain their own licenses. See LICENSE and LICENSE-DATA.md.
