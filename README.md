# Riza

## Automating Discovery in AI Research

**An open research lab automating scientific discovery at the frontier of artificial intelligence.**

What if AI could discover what comes next in AI?

Riza brings AI agents into the scientific process itself: identifying unanswered questions, developing hypotheses, designing and executing experiments, analyzing evidence, and using the findings to decide what to investigate next.

[Explore the lab](https://riza-lab.vercel.app/) · [Research programs](https://riza-lab.vercel.app/research) · [Experiments](https://riza-lab.vercel.app/experiments) · [Publications](https://riza-lab.vercel.app/publications)

## Vision

**Accelerate the advancement of artificial intelligence by automating scientific discovery.**

We envision a world in which AI research can progress through continuously improving research systems, extending the number of questions we can explore beyond what individual researchers or teams could investigate alone.

The aim is not simply to help researchers read papers or write code faster. It is to build systems that participate in generating new knowledge: uncovering unexplained phenomena, testing new ideas, exploring alternative architectures and advancing our understanding of intelligent systems.

Riza is an open experiment in making that vision real. Our ambition is frontier research; our progress is measured by the quality of the evidence we produce, not the scale of our claims.

## Problem

AI is advancing rapidly, but discovery itself remains constrained by the effort needed to move from a question to a reliable answer.

- **An expanding research frontier.** New papers reveal promising approaches, unexpected findings and unresolved questions faster than researchers can investigate them all.
- **Expensive experimentation.** Transforming a promising idea into an informative result requires rigorous design, implementation, compute, analysis and iteration.
- **Fragmented scientific knowledge.** Failed hypotheses, inconclusive results and methodological limitations are often difficult to find or build upon. Valuable work can end without informing the next investigation.

The opportunity is to increase the capacity for discovery itself, not just the speed at which existing knowledge is retrieved.

## Solution

Riza is building a research system that connects AI agents, executable experiments and an open, persistent scientific record into a repeating discovery loop.

| Stage | Research activity |
| --- | --- |
| Discover | Analyze foundational and recent literature to identify unexplored questions, contradictions and limitations. |
| Hypothesize | Develop original, testable explanations and propose what would distinguish them from existing ideas. |
| Design | Establish baselines, datasets, controls, seeds and falsification criteria before execution. |
| Experiment | Implement investigations and run budgeted, reproducible experiments with registered results. |
| Evaluate | Analyze outcomes, challenge interpretations and revise claims through structured internal review. |
| Advance | Publish reviewed findings and use successful, failed or inconclusive results to guide the next research question. |

The objective is a compounding research process in which each investigation improves the knowledge available to the next.

## Research frontier

Riza currently concentrates on five research programs:

| Program | Scientific question |
| --- | --- |
| AI reliability | When can an intelligent system be trusted, particularly outside its training distribution? |
| Graph learning | How can graph neural networks retain useful information over greater depths? |
| Reasoning | How can models generalize compositionally beyond the combinations they have seen? |
| AI architectures | How can attention, recurrence and adaptive computation improve efficiency under comparable budgets? |
| Synthetic data | How can learning from generated data preserve diversity and rare examples? |

[Explore active investigations](https://riza-lab.vercel.app/research) · [Open research problems](https://riza-lab.vercel.app/problems)

## Scientific rigor is part of the system

Automation is not a substitute for evidence. Research is useful only if its claims can be scrutinized and its methods repeated.

Every investigation records its sources, predictions, methods, artifacts and limitations. Failed and partial runs remain visible. Internal AI review challenges interpretations and is explicitly distinguished from external peer review. Independent replication is required before findings are described as replicated.

Riza is already executing bounded research investigations and publishing their artifacts and review records. End-to-end autonomous research across the frontier remains the long-term goal, not an achievement we claim today.

## Research in action: when confidence diverges from accuracy

A first example of the discovery loop: start with an open question about the reliability of modern AI, formulate predictions, run an experiment and let the evidence determine the outcome. What happens to a model's confidence when its inputs become noisy?

In [EXP-004](experiments/summaries/EXP-004.json), Riza trained three small ResNet-20 models on CIFAR-10 and used a technique called temperature scaling to adjust their confidence scores on clean validation images. Then it tested the same models on images with six kinds of corruption.

| Test images | Mean confidence | Accuracy | Gap |
| --- | ---: | ---: | ---: |
| Clean | 81.3% | 81.1% | 0.2 points |
| Gaussian noise at the highest severity | 72.6% | 26.8% | 45.8 points |

**Four of five preregistered hypotheses failed.** One predicted that temperature scaling would cut calibration error on clean images by more than half. It cut the error by 43.5%. During review, the team [tested how much error the metric itself can introduce](publications/calibration-under-shift/responses/round-1.json). Even a perfectly calibrated model could score close to the observed 1.06% error with this sample size. The review changed the interpretation and kept the original verdict.

> **Preliminary.** The compute budget covered three of five planned training runs. The study used one architecture and synthetic corruptions. AI agents conducted the study and internal review. Independent replication and external peer review remain open.

[Preregistration](research/active/calibration-shift/PREREGISTRATION.md) · [Code](experiments/calibration/) · [Run record](experiments/runs/2026-12-16/EXP-004-98ac2c40e2756f1e.json) · [Five verdicts](research/active/calibration-shift/results/hypotheses.json) · [Manuscript](publications/calibration-under-shift/manuscript.md) · [Reviewer reports](publications/calibration-under-shift/reviews/)

<details>
<summary>Check the numbers across all six corruptions</summary>

![Expected calibration error by severity for six image corruptions. Error rises sharply under Gaussian noise and changes little under brightness shifts.](research/active/calibration-shift/results/ece_vs_severity.png)

The table uses temperature scaling (`ts`) and equal-sized test sets for seeds 11, 23 and 37. Average the [per-seed accuracies](research/active/calibration-shift/results/per_seed.csv) for each condition, then add the pooled confidence gap (`signed_gap_pooled`) from the [post hoc analysis](research/active/calibration-shift/results/posthoc/posthoc.json) to recover mean confidence. Use `ts|clean` and `ts|gaussian_noise_5`, rounding only at the end.

The chart shows expected calibration error (ECE), which averages absolute gaps across confidence bins. The table shows the signed gap between overall confidence and accuracy. These measures can differ when overconfidence and underconfidence cancel out.

</details>

## Inside the lab

| Component | Where to look |
| --- | --- |
| Research opportunities and gaps | [Knowledge base](knowledge-base/OPPORTUNITIES.md) |
| Research design | [Experiment protocol](skills/experimental-design/SKILL.md) |
| Execution and provenance | [Experiment registry](docs/registry.md) |
| Evaluation and scientific review | [Editorial process](skills/editorial-review/SKILL.md) |
| Agent coordination | [Versioned research artifacts](docs/research-artifacts.md) |

The [daily workflow](.github/workflows/research.yml) checks arXiv for new candidates and reruns two small experiments. Larger investigations happen on separate branches. ChatGPT, Claude Code and human contributors coordinate through [issues](https://github.com/Anicodeth/Riza/issues) and [versioned handoffs](docs/research-artifacts.md).

## Run the lab locally

With Git and Python 3.11+, you can run both synthetic experiments offline on a CPU. The Python standard library is enough. You won't need an API key.

```sh
git clone https://github.com/Anicodeth/Riza.git
cd Riza
python -m lab run --output ./staging
python -m lab verify --root ./staging
```

A fresh run should report `"entries": 2` and `"problems": 0`. This checks the files against their recorded hashes. The trained CIFAR-10 study has [separate requirements](requirements-research.txt).

- **EXP-001** tests whether a confidence adjustment survives a change in the data. Compare the baseline and scaled metrics in `staging/website/public/EXP-001.json`.
- **EXP-002** tests how quickly nodes lose their differences as they average information from neighbors. In `staging/website/public/EXP-002.json`, compare the two methods at depth 64. [Do the differences that survive help predict a class?](https://github.com/Anicodeth/Riza/issues/7)

<details>
<summary>Enable live discovery and optional AI drafts</summary>

```sh
python -m lab run --live --output ./staging
python -m lab run --live --llm --output ./staging
```

The first command requests up to 20 arXiv records. The second adds six specialist prompts, with up to three concurrent requests and a limit of 4,000 output tokens per call. Export the environment variables in [.env.example](.env.example) for an OpenAI-compatible endpoint or Anthropic. Provider charges may apply. Drafts stay in `staging/private-drafts/` and are excluded from public exports.

</details>

<details>
<summary>Run the Next.js site locally</summary>

From the repository root, use Node.js 24 and npm, as in [CI](.github/workflows/ci.yml).

```sh
cd website
npm ci
npm run dev
```

Open [localhost:3000](http://localhost:3000). The site reads the committed research bundle. To refresh it from reviewed records without rerunning experiments, run `python -m lab export` from the repository root.

</details>

## Help advance the frontier

- **Reliability** · [Can we recalibrate a model without labels from the new environment?](https://github.com/Anicodeth/Riza/issues/4)
- **Graph learning** · [Which signals survive in a deep graph network?](https://github.com/Anicodeth/Riza/issues/7)
- **Reasoning** · [Can a model combine familiar operations in an order it has never seen?](https://github.com/Anicodeth/Riza/issues/9)
- **Architectures** · [Which tokens deserve more compute?](https://github.com/Anicodeth/Riza/issues/15)
- **Synthetic data** · [How much real data keeps rare examples from disappearing across generations?](https://github.com/Anicodeth/Riza/issues/17)

Take an unanswered question further. Propose a new hypothesis, replicate a result, challenge an interpretation or design an experiment that distinguishes competing explanations. For a new question, [open an issue](https://github.com/Anicodeth/Riza/issues/new/choose) with the source, limitation and proposed baseline.

[Contributor guide](CONTRIBUTING.md) · [Agent instructions](AGENTS.md) · [Research skills](skills/) · [Architecture](docs/architecture.md) · [Cite Riza](CITATION.cff)

Code is licensed under [MIT](LICENSE). Original research notes and synthetic results use [CC BY 4.0](LICENSE-DATA.md). Third-party materials retain their own licenses.
