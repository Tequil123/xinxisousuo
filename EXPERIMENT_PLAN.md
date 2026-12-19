# Fixed-budget augmentation transfer

Question: under identical model, data and optimizer budgets, does covering noise and photometric variation transfer to corruption families absent from training?

Scope: empirical educational study, not a new augmentation algorithm or state-of-the-art claim. Two 28x28 grayscale datasets; no extrapolation to natural images.

Before results: 10,000 fixed training samples, 2,000 disjoint clean validation samples, 3,000 fixed official-test samples per dataset. Three paired initialization seeds 11/22/33. Five epochs, batch 256, Adam lr .001. Select minimum clean validation NLL checkpoint. Four policies: clean; Gaussian noise; joint brightness/contrast; uniform clean/noise/photo mixture. No test-based tuning.

Evaluate clean plus 6 families x 3 severities, recording accuracy, NLL and 15-bin ECE. Family-seen corruptions: Gaussian, brightness, contrast; brightness .30/.45 and contrast .20 exceed training parameter support, so this group is not wholly in-distribution. Held-out families: average blur, zero-padded diagonal shift, central occlusion. Same test samples and noise realizations for all methods and seeds. These are custom corruptions, not MNIST-C or ImageNet-C.

Sanity: one epoch, 512 training/128 validation/128 test examples for one policy. Full: 24 runs sequentially on CPU. Keep checkpoints, split indices, epoch histories and all metrics. Aggregate mean and sample SD over seeds. Report all family/severity cells, including negative findings. No inferential p-values with three seeds.

ARIS source: vendor/aris at cc50a8d9471dc39dbda1c6487ffcb65deeda3e96. Applied experiment-bridge and paper-writing workflow guidance; assurance draft. Use fresh native review as same-family/provisional, never claim cross-family acceptance.
