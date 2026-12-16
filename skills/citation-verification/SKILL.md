---
name: citation-verification
description: Validate the bibliographic identity and publication status of every cited source against authoritative records before it enters the knowledge base or a manuscript.
version: 1.0.0
---
# Citation Verification

## Objective
Guarantee that every citation in the lab refers to a real work with correct title, authors, venue,
year, URL or DOI and publication status, and that the cited claim actually appears in it. Invented
DOIs, misattributed venues and silently upgraded preprints are treated as defects.

## Inputs
- A claim and its candidate source metadata (title, authors, year, venue, URL, DOI, arXiv ID).
- The status vocabulary enforced by `lab/models.py`: Peer-reviewed, Preprint, Technical report,
  Publisher correction, Unverified metadata.

## Outputs
- A verified `Paper` record suitable for `knowledge-base/papers.json` (with a `verified_on` date),
  or a mismatch report listing each failed field with the authoritative value.
- For arXiv sources, the exact version (vN) that was read.
- A note whenever a retraction, erratum or publisher correction exists.

## Method
1. Resolve the DOI through `https://doi.org/<doi>` and query Crossref
   (`https://api.crossref.org/works/<doi>`); confirm title, author order, container title and year.
   A DOI that does not resolve is rejected, never repaired by guessing.
2. For arXiv works open `https://arxiv.org/abs/<id>`; record the version read (v1, v2, ...), the
   submission history and any journal-ref or DOI field. Versions can differ in results.
3. Determine publication status from the original publisher or proceedings page (PMLR, NeurIPS
   proceedings, OpenReview decision, ACL Anthology, IEEE Xplore, ACM DL) and cross-check DBLP.
   An OpenReview submission without an accept decision is a Preprint, not Peer-reviewed.
   Workshop papers are labeled as workshop papers.
4. Match title, authors, venue, year, URL and publication status on the original publisher page.
5. Check for retractions and corrections: Crossref `update-to` / `updated-by` relations,
   the Retraction Watch database, and publisher notices.
6. Verify the claim: locate the supporting passage, table or theorem and record its location.
7. Use HTTPS URLs only (enforced by `Paper.validate`).

## Tools and references
- doi.org resolver, Crossref REST API, arXiv abs pages, DBLP, OpenReview, PMLR, ACL Anthology,
  Retraction Watch Database.
- `lab/models.py` `Paper.validate()`; `lab/sources.py` (arXiv records are candidates, never
  automatically peer reviewed).

## Example
guo2017 ("On Calibration of Modern Neural Networks", Guo, Pleiss, Sun, Weinberger): confirm the
paper appears in PMLR volume 70 (ICML 2017), so status is Peer-reviewed with the PMLR URL. The arXiv
record is noted separately with its version number. The claim "temperature scaling fits a single
scalar on validation NLL" is located in the paper's calibration-methods section and that location
is recorded. An arXiv candidate returned by `lab/sources.py discover` stays Preprint until a
proceedings or journal record is found.

## Evaluation criteria
- 0 unresolvable DOIs or dead primary URLs in `knowledge-base/papers.json`.
- 100% of records have status taken from a primary page, with `verified_on` no older than 365 days
  for actively cited sources.
- 100% of arXiv-only sources record an explicit version number.
- In an audit of 10 random citations, 10 of 10 cited claims are found at the recorded location.
- 0 sources labeled Peer-reviewed without a proceedings or journal record.
- Reject invented DOIs and unverified review status: any such case found counts as a failed audit.

## Known failure modes
- Hallucinated or mistyped DOIs that resolve to a different paper.
- Conflating an arXiv preprint with the later published version whose numbers changed.
- Treating an OpenReview submission or workshop presentation as main-track peer review.
- Author-order or name-variant errors (initials, diacritics, transliteration).
- Missing or unverifiable evidence and overclaiming. Mark blockers instead of filling gaps.

## Version history
- 0.1.0: initial lab protocol.
- 1.0.0 (2026-12-16): restructured to lab skill standard; added DOI/Crossref resolution, arXiv
  versioning, DBLP/OpenReview status checks and retraction/correction checks.
