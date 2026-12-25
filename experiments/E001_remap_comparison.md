# E001: Which remap keeps the image usable?

**Status: run on 2026-12-25.** Results: `experiments/E001/results/RESULTS.md`

**The run differs from the plan below; see "What was actually run" at the end.**

## Question

Does moving the image into 1–4 kHz cost classification accuracy, and is the log curve the reason?

## Hypotheses

- **H1 (main):** at the same `n_fft` (8192) and the same full 1–4 kHz view, the linear remap classifies better than the log remap (v5).
- **H2:** the linear remap stays within 5 points of the original I-GLA (no remap).
- **H3:** v5 classifies better than v3, once both are measured the same way.

## What we compare

| Name | Remap | `n_fft` | Band shown to the classifier | Why it is here |
|---|---|---|---|---|
| `image` | none, no audio | – | whole image | Ceiling: the best this classifier can do before sonification |
| `IGLA` | none | 1024 | 0–11025 Hz | The published method, our missing baseline |
| `v3` | log | 1024 | 1000–4000 Hz | First remap |
| `v4` | none, each pixel spread over 5 bins | 1024 | 0–11025 Hz | Added so that every method so far is covered |
| `v5` | log | 8192 | 1000–4000 Hz | Higher-resolution remap |
| `v6` | linear | 4096 | 1000–4000 Hz | The new method: 558 bins for 513 rows, about 12 s of audio instead of 24 s |
| `v6_8192` | linear | 8192 | 1000–4000 Hz | Control only: differs from v5 just in the curve, so it tests H1 |
| `v3_crop`, `v5_crop` | log | as above | 3400–4000 Hz | Same audio as v3 and v5 with the hand-picked crop, so the log remap also gets its best view |

Linear remap: `f_new = 1000 + 3000 · f_old / 11025`. It uses the same resampling code as v5, so only the curve changes.

## Problems in the old runs that this fixes

1. **The classifier never saw the left and right sides of the spectrogram.** The 1200 × 600 PNGs go through the standard ResNet transform (resize to 464 × 232, then centre crop to 224 × 224), which keeps only the middle 48% of the time axis. Time is the image's width, so about half of each image was cut off in both the v3 and v5 runs. *Fix:* resize the whole spectrogram to 224 × 224, with no crop.
2. **The spectrogram step was too coarse for v5** (`n_fft` 2048). *Fix:* use each variant's own `n_fft`, with hop = `n_fft`/2.
3. **The source images contain 5 exact duplicate pairs, and 3 of them sit across train and test** (motorcycle 55/94 and 39/77, Car 34/66). *Fix:* drop one image of each pair, leaving 395.
4. **`.ipynb_checkpoints` images were loaded as samples.** *Fix:* read files from an explicit list.
5. **Accuracy was averaged per batch**, which weights the smaller last batch too heavily. *Fix:* correct predictions divided by total images.
6. **The "frozen" ResNet was not fully frozen.** Training mode kept updating its batch-norm statistics. *Fix:* keep the backbone in eval mode.

## Method

- **Images:** grayscale, 513 × 128, flipped, as now. Griffin-Lim with 32 iterations, hop = `n_fft`/2, fixed random seed. Audio is checked for clipping.
- **Spectrogram:** dB relative to the maximum, 80 dB range, magma colours, as now. `image` gets the same rendering.
- **Classifier:** ResNet-152 (ImageNet V2 weights), new 4-class head, 25 epochs, Adam, lr 1e-3, batch 32.
- **Split:** 5-fold cross-validation, balanced by class, with the same folds for every variant. Each fold is still about 80/20, but every image is tested once, giving 395 test images instead of 80.
- **Seeds:** 3 per fold (42, 43, 44), so 15 trainings per variant.

## What we report

- **Main number:** final-epoch accuracy. Not the best epoch, because picking that uses the test set.
- Mean and spread over seeds, per-class accuracy, confusion matrix.
- Differences between variants with 95% confidence intervals (paired bootstrap over images).
- Secondary: correlation between the original image and the one recovered from the audio.

## How we decide

- **H1 supported** if the interval for `v6_8192` − `v5` is above 0. Linear then becomes the Module 1 remap.
- **H2 supported** if the interval for `v6` − `IGLA` is above −5 points, and rejected if it is entirely below −5. Anything else is inconclusive: 395 images may be too few to settle a 5-point margin.
- **H3 supported** if the interval for `v5` − `v3` is above 0.
- If the `_crop` versions beat linear, the squish is not the main problem and we rethink.
- If `image` is also low, the classifier or the small dataset is the limit, not the sonification.

## Cost and outputs

- Audio: 6 sets of 395 files, roughly 1.3 GB, in `data/E001/`. Nothing existing is overwritten.
- Training: with a fully frozen backbone, its features are computed once per image and only the small head is trained. That avoids 135 full trainings (the last full one took 491 s).
- Results in `experiments/E001/`, logs in `logs/`.

## Limits

- 400 images from one dataset. This says nothing yet about other datasets.
- The new numbers will not be comparable with the old 39.6% and 60.6%.
- Only exact duplicates were checked, not near-duplicates.
- PhaseNet is left out until the remap is settled.

## What was actually run

- Five versions: `IGLA`, `v3`, `v5`, `v6`, `v6_8192`. The user left out v4. `image`, `v3_crop` and `v5_crop` were not run either, so the log versions were only judged on the full 1–4 kHz view.
- One seed (42) instead of three, with 5 folds.
- The user's own training loop, unchanged, on the full ResNet-152 with its BatchNorm layers frozen (no precomputed features).
- Data in `data/E001_4Class/` (about 1.2 GB). Code: `sonification/controller.py`, `experiments/E001/resnet_all_versions.py`, `experiments/E001/report.py`.
- Image recovery correlation and a clipping check were not reported.
- Every audio file is saved at the same peak loudness. The old v5 files were very quiet (median peak 0.03), which wastes 16-bit precision.
- The colour range is fixed at −80 to 0 dB for every picture instead of being rescaled per picture.
