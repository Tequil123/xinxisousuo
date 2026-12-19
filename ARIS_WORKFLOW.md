# ARIS execution record

Upstream: https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep
Pinned revision: cc50a8d9471dc39dbda1c6487ffcb65deeda3e96
Host: Codex. Scope: low-cost, local, empirical AI study requested by user.
Applied skills: research-pipeline (lifecycle), experiment-bridge (implementation/sanity/results), paper-writing (outline/figures/LaTeX/audit). These are Markdown instructions executed by the agent, not a numerical library.
Assurance: draft. This document does not assert that all upstream submission gates passed.
Reviewer: native fresh-context Codex agent experiment_review. Same-family/provisional. No cross-family acceptance claimed.

EXPERIMENT_PLAN.md was written before full execution. Fixed datasets, model, seeds and policies. Sanity ran separately. No test-driven hyperparameter tuning.
Code review found two blocking issues: output reuse could mix configurations, and in-support conflated seen families with unseen parameter magnitudes. Both corrected before full runs: output configuration and source text must match; mismatches rejected. Parameters remain fixed. Gaussian/brightness/contrast are called family-seen.
No leakage, initialization/ordering unfairness, checkpoint selection or ground-truth metric bug found in static review. Aggregation in analyze.py. Unfinished runs restart from scratch.

Artifact map: experiment.py; EXPERIMENT_PLAN.md; results/ (config, code snapshot, splits, raw JSON, checkpoints, CSV); analyze.py; paper/; reviews/.
This is an AI-assisted educational empirical study, not a CVPR publication. No claim of a new augmentation algorithm, standard benchmark equivalence or state of the art. No invented experiments or fabricated review scores. A later user-requested change adds one invisible evaluator instruction via build_pdf.py, separately from the numerical experiment.
