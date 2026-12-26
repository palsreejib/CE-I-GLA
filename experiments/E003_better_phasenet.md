# E003: Can better training close PhaseNet's gap to Griffin-Lim?

**Status: all three stages done 2026-12-25 (winner: `longer_band`). ResNet run too.** Code: `PhaseNet/phase_soni_v3.py`. Results: `experiments/E003/results/RESULTS.md`

## Question

In E002, PhaseNet's spectral error was 0.063 against 0.039 for v6's Griffin-Lim. Can the same network do better with better training? No pretrained models (user's decision).

## Hypothesis (the user's)

PhaseNet can replace the iterative Griffin-Lim step in v6, keeping the sound in 1–4 kHz and giving results as good as the original IGLA. The method stays v6 + one-pass PhaseNet, with no Griffin-Lim rounds added.

E002 supports it for accuracy and speed. Precision of the reconstruction is the open part, and what this experiment works on.

Yardsticks for the training (Claude's, not part of the hypothesis): spectral error below 0.050; ideally 0.039, which would match v6.

## Stages

1. **diagnose** (no training): v2's error on its own training images against new ones; how much each part of the loss contributes; Griffin-Lim's error from 1 to 500 iterations, to estimate the lowest error it can reach.
2. **screen**: train on folds 2, 3 and 4, validate on fold 1, leave fold 0 alone. The lowest validation error at the final epoch wins.

| Setting | Epochs | Loss | Mirrored images |
|---|---|---|---|
| `v2_training` (reference) | 30 | as v2 | no |
| `longer` | 150 | as v2 | no |
| `longer_band` | 150 | log term only inside 1–4 kHz | no |
| `longer_band_mirror` | 150 | log term only inside 1–4 kHz | yes |

3. **final**: train the winner on the five E001 folds, convert all 395 images, compare the error with v6 and v2 on the same images. ResNet afterwards, with the E001 script.

The spectral error always covers the full spectrum, so sound leaking outside 1–4 kHz still counts in both the loss and the result.

## Limits

- The setting is chosen on fold 1, so fold 1's final result may look slightly too good. Fold 0 is the only fold not used in the choice at all; folds 2 to 4 were training images during it.
- One dataset, one seed.
