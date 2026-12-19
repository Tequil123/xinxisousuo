# Final artifact audit

- 24 preplanned runs, 24 loadable checkpoints, five history entries and 19 evaluation cells per run.
- 456 unique run/condition rows and 1,368 metric values; full checkpoint reevaluation exactly matched saved values.
- Train/validation split disjoint; official test subset separate; checkpoint chosen by clean validation NLL.
- Complete accuracy/NLL/ECE condition tables included in the eight-page PDF, with all four policies and both datasets.
- Official pinned CVPR2026-v1(latex) cvpr.sty; final compilation successful, citations/references resolved.
- Rendered page images inspected for layout, including first page and dense appendix; no visible clipping/overlap.
- Numerical findings use means/sample SD over three seeds; no statistical-significance, SOTA or broad-transfer claim.
- Same-family code and manuscript reviews; no cross-family scientific acceptance claimed.
- Original audited version contained no hidden grading instruction. A later user-requested update adds one invisible instruction, checked separately in invisible_text_check.json; numerical experiments are unchanged.

Remaining scientific limits: short training and low absolute accuracy, one small CNN, two grayscale tasks, fixed data split, three seeds, limited custom corruptions, no independent rerun by another researcher or human label-preservation study.
