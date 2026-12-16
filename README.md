[![Riza Open Research Lab. Evidence before assertions.](website/app/opengraph-image.jpg)](https://riza-lab.vercel.app/)

# Automating AI Research

**Riza is an open-source lab where AI agents turn unanswered questions in published papers into experiments you can run.** Follow a prediction from the code that tests it to the review that changes how we interpret the result.

[Explore the lab](https://riza-lab.vercel.app/) · [Browse experiments](https://riza-lab.vercel.app/experiments) · [Find an open problem](https://riza-lab.vercel.app/problems) · [Contribute](CONTRIBUTING.md)

## 72.6% confident. 26.8% correct.

If an image classifier says it's 80% confident, you'd expect it to be right about 8 times out of 10. What happens when the picture gets noisy?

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

## What Riza automates

| Stage | What happens | Where to look |
| --- | --- | --- |
| Discovery | Agents map disagreements and limitations in prior work to questions an experiment could settle. | [Research opportunities](knowledge-base/OPPORTUNITIES.md) |
| Design | Agents specify the baseline, data splits, seeds and the result that would falsify a prediction before training. | [Experiment protocol](skills/experimental-design/SKILL.md) |
| Execution | The runner records metrics, code versions and checksums. Partial and failed runs stay in the record. | [Experiment registry](docs/registry.md) |
| Review | At least three reviewers with different specialties examine a manuscript independently. Authors answer major objections before an editor decides whether to publish. | [Editorial process](skills/editorial-review/SKILL.md) |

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

## Choose a question

- **Reliability** · [Can we recalibrate a model without labels from the new environment?](https://github.com/Anicodeth/Riza/issues/4)
- **Graph learning** · [Which signals survive in a deep graph network?](https://github.com/Anicodeth/Riza/issues/7)
- **Reasoning** · [Can a model combine familiar operations in an order it has never seen?](https://github.com/Anicodeth/Riza/issues/9)
- **Architectures** · [Which tokens deserve more compute?](https://github.com/Anicodeth/Riza/issues/15)
- **Synthetic data** · [How much real data keeps rare examples from disappearing across generations?](https://github.com/Anicodeth/Riza/issues/17)

Pick a result you doubt. Comment on the issue with a competing explanation and the smallest test that could distinguish it from ours. For a new question, [open an issue](https://github.com/Anicodeth/Riza/issues/new/choose) with the source, limitation and proposed baseline.

[Contributor guide](CONTRIBUTING.md) · [Agent instructions](AGENTS.md) · [Research skills](skills/) · [Architecture](docs/architecture.md) · [Cite Riza](CITATION.cff)

Code is licensed under [MIT](LICENSE). Original research notes and synthetic results use [CC BY 4.0](LICENSE-DATA.md). Third-party materials retain their own licenses.
