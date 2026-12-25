# E002 results

395 images, 5 folds, seed 42. IGLA and v6 come from E001. Intervals are 95% bootstrap over images.

| Version | Accuracy | 95% interval | Bus | Car | Truck | motorcycle | Spectral error (lower is better) | Image correlation (higher is better) |
|---|---|---|---|---|---|---|---|---|
| IGLA | **95.9%** | 93.9 to 97.7 | 97% | 94% | 94% | 99% | 0.0354 | 0.9973 |
| v6 | **95.9%** | 93.9 to 97.7 | 98% | 94% | 93% | 99% | 0.0387 | 0.9879 |
| phase_soni_v2 | **95.4%** | 93.2 to 97.5 | 97% | 93% | 93% | 99% | 0.0632 | 0.9841 |
| random_phase | **81.3%** | 77.5 to 85.1 | 76% | 85% | 68% | 97% | 0.4251 | 0.7472 |

## Differences on the same images

| Comparison | Accuracy (points) | 95% interval | Spectral error | 95% interval | Image correlation | 95% interval |
|---|---|---|---|---|---|---|
| phase_soni_v2 minus v6 | -0.5 | -1.5 to +0.5 | +0.0245 | +0.0230 to +0.0259 | -0.0037 | -0.0041 to -0.0035 |
| phase_soni_v2 minus IGLA | -0.5 | -1.8 to +0.8 | +0.0278 | +0.0264 to +0.0292 | -0.0132 | -0.0141 to -0.0123 |
| phase_soni_v2 minus random_phase | +14.2 | +10.4 to +18.0 | -0.3619 | -0.3635 to -0.3603 | +0.2369 | +0.2302 to +0.2437 |
| v6 minus random_phase | +14.7 | +10.9 to +18.5 | -0.3864 | -0.3867 to -0.3860 | +0.2407 | +0.2338 to +0.2477 |

Speed on the same GPU, one image: PhaseNet 4.5 ms, Griffin-Lim (32 iterations) 21.5 ms.
