# Riza

## Automating Discovery in AI Research

An open research lab building autonomous systems for scientific discovery in artificial intelligence.

[Explore Riza](https://riza-lab.vercel.app/) · [Research](https://riza-lab.vercel.app/research) · [Open problems](https://riza-lab.vercel.app/problems)

## Vision

**Make scientific discovery itself a capability of artificial intelligence.**

AI is changing how we solve problems. Its next frontier is learning how to ask new questions, develop original ideas and discover better ways to build intelligent systems.

Riza is founded on the belief that intelligent systems can become active participants in the advancement of AI research, expanding the range of scientific questions we can investigate and the knowledge we can uncover.

## Problem

The frontier of AI is expanding across learning, reasoning, computation and the nature of intelligence itself. Every advance exposes new questions, many of which remain unexplored.

Scientific progress depends on more than access to information. It requires original thinking, mathematical reasoning, experimentation and the ability to pursue uncertainty over time. The capacity to investigate these questions is limited by researcher time and computational resources.

What would become possible if we could expand that capacity?

## Solution

Riza is building autonomous research systems that can identify fundamental questions, develop original hypotheses, design experiments and refine their understanding in light of new evidence.

Rather than automate individual research tasks in isolation, Riza aims to connect them into a system capable of sustained scientific inquiry. Each investigation should open new directions for the next.

The long-term goal is to accelerate the discovery of new learning methods, architectures and principles of intelligence. Riza is an early-stage research initiative working toward that goal.

## Research

| Research area | Scientific focus |
| --- | --- |
| **AI reliability** | Understanding when intelligent systems are trustworthy, how they behave outside their training distributions and how to make their predictions reliable. |
| **Graph learning** | Understanding how relational structure shapes learning, and developing models that preserve useful information across deep graph propagation. |
| **Reasoning** | Investigating how intelligent systems combine knowledge, generalize systematically and solve unfamiliar problems. |
| **AI architectures** | Exploring the computational structures that make intelligent systems more capable and efficient. |
| **Synthetic data** | Understanding how generated training data affects learning, diversity and the retention of rare information. |

[Explore the research programs](https://riza-lab.vercel.app/research)

## Open research

Riza is an open laboratory. Researchers, engineers and students can explore the scientific questions, contribute ideas and build on the work.

- [Open research problems](https://riza-lab.vercel.app/problems)
- [Publications](https://riza-lab.vercel.app/publications)
- [Experiments](https://riza-lab.vercel.app/experiments)
- [Literature](https://riza-lab.vercel.app/papers)
- [Research methodology](https://riza-lab.vercel.app/method)

Scientific claims and their supporting evidence are documented in the corresponding research records.

## Contribute

Explore an [open issue](https://github.com/Anicodeth/Riza/issues), propose a scientific question or pursue an existing investigation. See the [contributor guide](CONTRIBUTING.md) and [research charter](RESEARCH_CHARTER.md) to get started.

## Technical documentation

<details>
<summary>Run Riza locally</summary>

With Git and Python 3.11+, run the default synthetic experiments offline on a CPU:

```sh
git clone https://github.com/Anicodeth/Riza.git
cd Riza
python -m lab run --output ./staging
python -m lab verify --root ./staging
```

A fresh run should report `"entries": 2` and `"problems": 0`. The trained CIFAR-10 study has [separate requirements](requirements-research.txt).

For live arXiv discovery and optional model-assisted drafts:

```sh
python -m lab run --live --output ./staging
python -m lab run --live --llm --output ./staging
```

Configure an OpenAI-compatible endpoint or Anthropic using [.env.example](.env.example). Provider charges may apply. Drafts stay in `staging/private-drafts/` and are excluded from public exports.

Run the website with Node.js 24:

```sh
cd website
npm ci
npm run dev
```

Open [localhost:3000](http://localhost:3000). To update the research bundle from reviewed records, run `python -m lab export` from the repository root.

</details>

[Architecture](docs/architecture.md) · [Research skills](skills/) · [Experiment registry](docs/registry.md) · [Research artifacts](docs/research-artifacts.md) · [Agent instructions](AGENTS.md) · [Citation](CITATION.cff)

Code is licensed under [MIT](LICENSE). Original research notes and synthetic results use [CC BY 4.0](LICENSE-DATA.md). Third-party materials retain their own licenses.
