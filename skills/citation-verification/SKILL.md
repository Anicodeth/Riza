---
name: citation-verification
version: 0.1.0
description: Validate bibliographic identity.
---
# Objective
Validate bibliographic identity.
# Inputs
claim and source metadata.
# Outputs
verified citation record or flagged mismatch.
# Method
Match title, authors, venue, year, URL and publication status on original publisher page.
# Evaluation
Reject invented DOIs and unverified review status.
# Failure modes
Missing or unverifiable evidence, unrecorded methodological changes, overclaiming and unverifiable output. Mark blockers instead of filling gaps.
# Example
Apply to R-001 or R-002, link the source ID, record any missing prerequisites and create an issue if direct validation cannot be completed.
# Version history
0.1.0: initial lab protocol. Evaluate and revise through research-process-improvement.
