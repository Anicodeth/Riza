---
name: formal-proof-verification
version: 0.1.0
description: Validate formal statements.
---
# Objective
Validate formal statements.
# Inputs
formal specification and candidate proof.
# Outputs
checked proof artifact or failure log.
# Method
Use a specified proof assistant; build in clean environment; check no admitted axioms.
# Evaluation
Never label as formally verified without successful independent build.
# Failure modes
Missing or unverifiable evidence, unrecorded methodological changes, overclaiming and unverifiable output. Mark blockers instead of filling gaps.
# Example
Apply to R-001 or R-002, link the source ID, record any missing prerequisites and create an issue if direct validation cannot be completed.
# Version history
0.1.0: initial lab protocol. Evaluate and revise through research-process-improvement.
