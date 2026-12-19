# Independent code review record

Reviewer: native Codex fresh context, experiment_review. Same-family/provisional.
Inputs: experiment.py and EXPERIMENT_PLAN.md. Scope: static code/plan review, followed by a static fix check; no claim of independent experimental replication.

Initial findings:
1. BLOCKING: output config and split files were overwritten before checking existing output; filename-only skip could mix incompatible runs. Fixed before full execution by comparing config and full source text before reuse, rejecting mismatches.
2. BLOCKING: in-support terminology overstated support overlap. Fixed to family-seen, with explicit brightness .30/.45 and contrast .20 extrapolation caveat.
3. Nonblocking: aggregation absent in experiment.py. Implemented separately in analyze.py with ddof=1.
4. Checkpoints lack optimizer/RNG state. Documented restart-from-initialization behavior for unfinished runs.

Reviewer confirmed: disjoint official-training train/val slices and official-test evaluation; paired initialization and order; separate augmentation RNG; fixed evaluation noise; clean-validation-NLL checkpoint selection; real dataset labels for accuracy/NLL/ECE.

Follow-up at E:/aris_lowcost_vision_20261220 confirmed config/source guard precedes overwrites, sanity/full output separation, full experiment snapshot equality, corrected terminology and fixed full protocol. Remaining checkpoint/history/metric completeness is covered by verify.py and verification.json after all runs.

This is a faithful summary of the review responses, not a fabricated score or cross-family acceptance certificate.
