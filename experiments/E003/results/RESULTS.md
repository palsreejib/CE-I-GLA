# E003 results

395 images, 5 folds, seed 42. IGLA and v6 come from E001, phase_soni_v2 and random_phase from E002.

| Version | Accuracy | Correct | Bus | Car | Truck | motorcycle | Spectral error (lower is better) | Image correlation (higher is better) |
|---|---|---|---|---|---|---|---|---|
| IGLA | **95.9%** | 379 | 97% | 94% | 94% | 99% | 0.0354 | 0.9973 |
| v6 | **95.9%** | 379 | 98% | 94% | 93% | 99% | 0.0387 | 0.9879 |
| phase_soni_v2 | **95.4%** | 377 | 97% | 93% | 93% | 99% | 0.0632 | 0.9841 |
| phase_soni_v3 | **95.7%** | 378 | 97% | 94% | 93% | 99% | 0.0372 | 0.9887 |
| random_phase | **81.3%** | 321 | 76% | 85% | 68% | 97% | 0.4251 | 0.7472 |

## phase_soni_v3 against the others, same images

| Compared with | Accuracy (points) | 95% interval | Only v3 right | Only the other right |
|---|---|---|---|---|
| IGLA | −0.3 | −1.4 to +0.9 | 2 | 3 |
| v6 | −0.3 | −1.1 to +0.6 | 1 | 2 |
| phase_soni_v2 | +0.3 | −0.9 to +1.4 | 3 | 2 |
| random_phase | +14.4 | +10.7 to +18.2 | 61 | 4 |

Accuracy intervals here use the normal approximation for paired differences; E001 and E002 used a bootstrap.

Spectral error, v3 minus v6: −0.0015 (−0.0027 to −0.0002, bootstrap over images). By fold, v3 / v6: 0.0408 / 0.0390, 0.0344 / 0.0391, 0.0351 / 0.0385, 0.0368 / 0.0383, 0.0391 / 0.0386.

Not covered: other seeds, other datasets, speed of v3 (same network as v2, which took 4.5 ms against 21.5 ms for Griffin-Lim), how the audio sounds.
