---
name: research-opportunity-discovery
description: Mine verified literature for high-value open questions by extracting stated limitations, mapping contradictions and tracing citations, then score candidates on impact, tractability, cost and novelty.
version: 1.0.0
---
# Research Opportunity Discovery

## Objective
Turn a literature review into a ranked, evidence-backed list of research opportunities the lab can
actually pursue, separating genuine gaps from questions already answered elsewhere.

## Inputs
- Output of `deep-literature-review` (comparison table and conflict list) for a domain.
- `knowledge-base/papers.json`, `research/open-problems/backlog.json` and the Q-*.md briefs.
- The lab resource envelope (CPU-only by default; accelerator availability; agent hours).

## Outputs
- Candidate opportunities, each with: question, originating evidence (source IDs and locations),
  type (limitation, contradiction, untested assumption, cross-domain transfer), score vector, and
  the novelty-search record.
- Proposed new or updated entries for `research/open-problems/backlog.json`.
- A `ResearchNote` exchange artifact summarizing the ranking and the rejected candidates.

## Method
1. Gap mining: extract every stated limitation and future-work item from full-text sources and
   normalize each into a question of the form "Does X hold when Y changes?".
2. Untested assumptions: list assumptions in method sections (i.i.d. test data, fixed graph,
   homophily, stationarity, matched tuning budgets) that no source varied.
3. Contradiction mapping: for each conflict from the review, record the protocol difference; the
   opportunity is the experiment that discriminates between the competing explanations.
4. Citation tracing: backward to find the original formulation; forward ("cited by" in Semantic
   Scholar or Google Scholar) to check whether follow-up work already closed the gap.
5. Novelty check: run at least 3 phrasings of the question on arXiv, OpenReview and Semantic
   Scholar over the last 3 years; record queries, dates and the closest prior work. Novelty is
   claimed only relative to that recorded search.
6. Score each candidate 1 to 5 on impact (how many results depend on the assumption),
   tractability (a falsifiable test exists at lab scale), cost (inverse of compute and data
   acquisition effort) and novelty (distance from closest prior work). Report the vector, not only
   the sum; break ties by tractability.
7. Keep a rejected list with reasons (already answered, untestable, too costly).

## Tools and references
- Semantic Scholar, OpenReview, arXiv listings, DBLP.
- `research/open-problems/`, `knowledge-base/papers.json`.
- Companion skills: `deep-literature-review`, `citation-verification`, `hypothesis-generation`.

## Example
From oono2020 (graph neural networks exponentially lose expressive power for node classification),
the limitation that the analysis concerns linear propagation on a fixed graph yields R-002 and
backlog items Q-005 to Q-008. Contradiction mapping notes that residual and initial-connection
architectures report deep models without collapse; the discriminating experiment is EXP-002's plain
vs initial-residual diffusion, extended to irregular graphs and trained GCN/GAT baselines. Scores:
impact 4, tractability 5 (CPU-feasible), cost 5, novelty 2 (mechanism well studied), so it ranks as
a reproduction-and-extension opportunity rather than a novel claim.

## Evaluation criteria
- 100% of candidates cite at least 1 source ID and location for their originating evidence.
- 100% of candidates carry a dated novelty search with at least 3 queries.
- At least 30% of reviewed candidates are explicitly rejected with a reason.
- Every top-5 candidate has a falsifiable test sketch that fits the stated resource envelope.
- In a later audit, fewer than 1 in 10 promoted candidates is found already answered in prior work.

## Known failure modes
- Mistaking "not in the papers I read" for "unknown".
- Ranking by excitement rather than by the recorded score vector.
- Opportunities that are unfalsifiable reframings of existing results.
- Ignoring compute cost so the top item cannot be executed.
- Missing or unverifiable evidence and overclaimed novelty. Mark blockers instead of filling gaps.

## Version history
- 1.0.0 (2026-12-16): initial version.
