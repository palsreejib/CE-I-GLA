# E004: How close are the spectrogram pictures to the original images?

Written before the run. Results: `experiments/E004/results/RESULTS.md`

## Question

PSNR and SSIM between each original image and its saved spectrogram picture, for the three methods kept for Phase 1 (user's decision, 2026-12-26):

| Name | Remap | Phase | Pictures |
|---|---|---|---|
| `IGLA` | none | Griffin-Lim, 32 iterations | `data/E001_4Class/sonification_IGLA_spectrogram` |
| `v6` | linear, 1–4 kHz | Griffin-Lim, 32 iterations | `data/E001_4Class/sonification_v6_spectrogram` |
| `phase_soni_v3` | linear, 1–4 kHz | PhaseNet, one pass | `data/E003_PhaseNet/sonification_phase_soni_v3_spectrogram` |

## Method

- Input: the existing 224 × 224 pictures of the 395 images. No audio is made and nothing is retrained.
- The pictures show decibels (−80 to 0) in magma colours. The colours are looked up to get the decibels back, then turned into brightness (0 to 1).
- The original goes through the same steps as in the pipeline: grayscale, 513 × 128, divided by its maximum, resized to 224 × 224 like the pictures.
- **Main result: brightness, matched.** One brightness factor per image and method (least squares), because each picture is scaled to its own loudest point.
- Also reported: brightness without matching, and the decibel pictures as drawn (what ResNet sees, without the colours).
- PSNR with peak 1. SSIM: standard settings (Gaussian window, sigma 1.5, 11 × 11, K1 0.01, K2 0.03).
- **Original as a picture:** the original drawn as a decibel picture with no audio step, to show what the picture format alone changes.
- Differences on the same images, with 95% bootstrap intervals over images.

## Limits

- One dataset, one seed.
- The pictures are 224 × 224, so detail finer than that is not judged.

## Changed after the first run

- "Original as a picture" was first called "picture limit". It scored below IGLA in the main result, so it is not a limit: the pictures were shrunk to 224 x 224 in decibels, while the original was shrunk in brightness.
- Added a view where the original is shrunk in decibels too, so that the resizing is the same on both sides. The planned main result is unchanged.
