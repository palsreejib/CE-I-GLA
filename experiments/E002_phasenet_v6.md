# E002: Can PhaseNet replace Griffin-Lim in v6?

Written before the run. Results: `experiments/E002/results/RESULTS.md`

## Question

v6 is IGLA plus a linear remap into 1–4 kHz, with the phase found by 32 rounds of Griffin-Lim. `phase_soni_v2` keeps the v6 remap and predicts the phase in one pass with the U-Net from `PhaseNet/unet.py`.

1. Does the PhaseNet reconstruction work?
2. Is it better than the original method (IGLA), and than v6?

## What we compare

| Name | Remap | Phase | Source |
|---|---|---|---|
| `IGLA` | none | Griffin-Lim, 32 iterations | E001, not rerun |
| `v6` | linear | Griffin-Lim, 32 iterations | E001, not rerun |
| `phase_soni_v2` | linear | PhaseNet, one pass | new |
| `random_phase` | linear | random, no reconstruction | new, control |

If `random_phase` classifies as well as the others, ResNet accuracy cannot tell good phase from bad, and only the reconstruction measures can.

## Hypotheses

- **H1:** `phase_soni_v2` accuracy is within 3 points of `v6` (the 95% interval of the difference stays above −3).
- **H2:** it is faster than Griffin-Lim on the same GPU, but has a higher spectral error.

## Method

- Network, loss and training settings are those of `phase_soni_v1` (30 epochs, Adam 3e-4, batch 8). Only the remap and the split change.
- Five PhaseNets, one per E001 fold. Each image's audio comes from the network that never saw it.
- Same 395 images, folds, picture rendering, ResNet-152 script and seed (42) as E001.
- Reconstruction measures, all taken from the saved audio: spectral error (against each method's own target, after matching loudness; lower is better) and correlation between the original image and the one recovered from the audio (higher is better).

## Limits

- One dataset, one seed.
- The classifier's training pictures come from PhaseNets that saw its test images, without labels.
