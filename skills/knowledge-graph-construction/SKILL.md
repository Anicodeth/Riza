---
name: knowledge-graph-construction
description: Build and maintain a provenance-tracked JSON knowledge graph linking papers, methods, datasets, claims, assumptions and open problems, deduplicated by DOI or arXiv id, to find research opportunities rather than accumulate titles.
version: 1.0.0
---
# Knowledge Graph Construction

## Objective
Represent what the lab knows as typed nodes and typed, sourced edges, so that contradictions, untested assumptions, missing baselines and open problems become queryable. Every edge must say who asserted it, based on what, and when.

## Inputs
- Verified paper records from `knowledge-base/papers.json` (via citation-verification).
- Structured extractions from deep-literature-review: methods, datasets, claims, assumptions, reported results.
- Lab artifacts: registry records, Hypothesis and ReviewFinding exchange artifacts, open problems in `research/open-problems/`.

## Outputs
- A JSON graph (nodes and edges arrays) with a schema version, stored as a reviewable file; a proposed change is a PR diff.
- Opportunity queries and their results (e.g. claims without replications, assumptions contradicted elsewhere), recorded as ResearchNote artifacts.
- A validation report (dangling references, duplicate identities, edges without provenance).

## Method
1. Node schema. Each node has `id`, `type`, `label` and type-specific fields:
   - `paper`: lab source id, DOI and/or arXiv id, publication status;
   - `method`: name, defining paper id;
   - `dataset`: name, version, sha256 if held by the lab;
   - `claim`: statement, evidence status (Speculative through Peer-reviewed), source paper or registry sha256;
   - `assumption`: statement, scope;
   - `open_problem`: Q-id, question.
2. Edge schema. Each edge has `source`, `target`, `type` and `provenance`. Types: `cites` (paper to paper), `extends` (method or paper to method), `contradicts` (claim to claim), `evaluates_on` (paper or claim to dataset), `refutes` (registry run or claim to claim), plus `assumes` (claim or method to assumption) and `addresses` (project or method to open problem).
3. Provenance on every edge: `{"asserted_by": agent or person, "evidence": [paper id with section or page, or registry sha256], "extracted_on": ISO date, "status": "extracted" or "verified"}`. Edges without evidence are rejected.
4. Deduplicate identities. Normalize DOIs (lowercase, strip `https://doi.org/`) and arXiv ids (strip version suffix `v1` etc. for identity, keep version as an attribute). A DOI match or arXiv match merges nodes; when a preprint and its published version both exist, keep one paper node with both identifiers and record the publication status of the published version.
5. Validate: unique ids; every edge endpoint exists; edge type allowed for the endpoint types (e.g. `cites` only between papers); no self-loops for `contradicts`; JSON parses with `allow_nan=False` semantics.
6. Query for opportunities:
   - claims with status Preliminary or Experimentally supported and no `refutes` or replication edge;
   - assumption nodes shared by many claims but never directly tested;
   - `contradicts` pairs evaluated on different datasets (possible dataset dependence);
   - open problems with no `addresses` edge.
7. Keep the graph append-friendly: corrections change edge `status` or add `refutes` edges rather than deleting history.

## Tools and references
- Python stdlib `json` for storage and validation (core stays dependency-free); `knowledge-base/papers.json` as the paper-node source of truth.
- Crossref and arXiv APIs for identifier resolution (bounded requests, see `lab/sources.py`).
- Hogan et al., "Knowledge Graphs", ACM Computing Surveys 2021; W3C PROV-O for provenance concepts.

## Example
Nodes: paper `guo2017`, method `temperature-scaling` (defined by guo2017), dataset `cifar-100`, claim C1 "temperature scaling reduces ECE on in-distribution test sets", assumption A1 "validation and test are identically distributed", open problem Q-001 "When does temperature scaling break under shift?". Edges: `guo2017 evaluates_on cifar-100`; C1 `assumes` A1; project R-001 `addresses` Q-001; EXP-001 registry record (sha256 6646151...) attached as evidence on a claim about synthetic shift. The opportunity query "claims assuming A1 with no shifted evaluation" surfaces C1 and justifies R-001.

## Evaluation criteria
- 100% of edges carry provenance with at least 1 evidence reference; validator reports 0 edges without evidence.
- 0 duplicate paper nodes sharing a normalized DOI or arXiv id.
- 0 dangling edge endpoints and 0 type-disallowed edges in the validation report.
- Every open problem Q-001..Q-020 has at least 1 incoming `addresses` edge or is listed as unaddressed by the opportunity query.
- Spot audit of 10 random edges: at least 9 supported by the cited source section.

## Known failure modes
- Edges extracted from abstracts asserted as verified facts.
- Duplicate nodes for preprint and published versions, splitting citation evidence.
- `contradicts` edges between claims that differ only in setting or metric definition.
- Graph growth without queries: titles accumulated, no opportunities found.
- Fabricated identifiers; unresolved ids must remain flagged, not guessed.

## Version history
- 1.0.0 (2026-12-16): initial version.
