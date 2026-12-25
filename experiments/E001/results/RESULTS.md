# E001 results

395 images, each tested once per seed (5 folds, seeds 42). Accuracy after the final epoch. Chance is 25%. Intervals are 95% bootstrap over images.

| Version | Accuracy | 95% interval | Bus | Car | Truck | motorcycle | Energy in 1–4 kHz |
|---|---|---|---|---|---|---|---|
| IGLA | **95.9%** | 93.9 to 97.7 | 97% | 94% | 94% | 99% | 21.3% |
| v3 | **72.4%** | 67.8 to 76.7 | 66% | 78% | 58% | 89% | 100.0% |
| v5 | **78.0%** | 73.7 to 81.8 | 76% | 81% | 65% | 91% | 100.0% |
| v6 | **95.9%** | 93.9 to 97.7 | 98% | 94% | 93% | 99% | 100.0% |
| v6_8192 | **95.9%** | 93.9 to 97.7 | 97% | 94% | 94% | 99% | 100.0% |

Per seed: IGLA 95.9%; v3 72.4%; v5 78.0%; v6 95.9%; v6_8192 95.9%

## Differences on the same images (percentage points)

| Comparison | Difference | 95% interval |
|---|---|---|
| H1: linear vs log, same n_fft | +18.0 | +14.2 to +22.0 |
| H2: v6 vs original | +0.0 | -0.8 to +0.8 |
| H3: v5 vs v3 | +5.6 | +1.3 to +9.6 |
| v6 vs v5 | +18.0 | +13.9 to +22.0 |
| v6 vs v3 | +23.5 | +19.0 to +28.1 |
| v6_8192 vs original | +0.0 | +0.0 to +0.0 |
| v6 at 4096 vs 8192 | +0.0 | -0.8 to +0.8 |

## Confusion matrices (rows = true class, averaged over seeds)

**IGLA**

| | Bus | Car | Truck | motorcycle |
|---|---|---|---|---|
| Bus | 97.0 | 0.0 | 1.0 | 2.0 |
| Car | 1.0 | 92.0 | 5.0 | 0.0 |
| Truck | 2.0 | 3.0 | 94.0 | 1.0 |
| motorcycle | 0.0 | 1.0 | 0.0 | 96.0 |

**v3**

| | Bus | Car | Truck | motorcycle |
|---|---|---|---|---|
| Bus | 66.0 | 7.0 | 25.0 | 2.0 |
| Car | 6.0 | 76.0 | 9.0 | 7.0 |
| Truck | 29.0 | 8.0 | 58.0 | 5.0 |
| motorcycle | 1.0 | 8.0 | 2.0 | 86.0 |

**v5**

| | Bus | Car | Truck | motorcycle |
|---|---|---|---|---|
| Bus | 76.0 | 1.0 | 21.0 | 2.0 |
| Car | 2.0 | 79.0 | 13.0 | 4.0 |
| Truck | 21.0 | 9.0 | 65.0 | 5.0 |
| motorcycle | 1.0 | 6.0 | 2.0 | 88.0 |

**v6**

| | Bus | Car | Truck | motorcycle |
|---|---|---|---|---|
| Bus | 98.0 | 0.0 | 1.0 | 1.0 |
| Car | 1.0 | 92.0 | 5.0 | 0.0 |
| Truck | 2.0 | 4.0 | 93.0 | 1.0 |
| motorcycle | 0.0 | 1.0 | 0.0 | 96.0 |

**v6_8192**

| | Bus | Car | Truck | motorcycle |
|---|---|---|---|---|
| Bus | 97.0 | 0.0 | 2.0 | 1.0 |
| Car | 1.0 | 92.0 | 5.0 | 0.0 |
| Truck | 2.0 | 3.0 | 94.0 | 1.0 |
| motorcycle | 0.0 | 1.0 | 0.0 | 96.0 |
