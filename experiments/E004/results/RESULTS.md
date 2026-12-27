# E004 results

395 images, saved spectrogram pictures against the original images. Higher is better for both. Intervals are 95% bootstrap over images. Plan: `experiments/E004_psnr_ssim.md`

## Brightness, matched (main result)

| Version | PSNR (dB) | 95% interval | SSIM | 95% interval |
|---|---|---|---|---|
| original as a picture | 34.23 | 33.88 to 34.61 | 0.9802 | 0.9789 to 0.9813 |
| IGLA | 35.02 | 34.74 to 35.31 | 0.9764 | 0.9753 to 0.9775 |
| v6 | 32.21 | 31.97 to 32.44 | 0.9652 | 0.9640 to 0.9664 |
| phase_soni_v3 | 32.09 | 31.84 to 32.34 | 0.9695 | 0.9685 to 0.9705 |

| Difference, same images | PSNR (dB) | 95% interval | SSIM | 95% interval | Images where the first has higher PSNR / SSIM |
|---|---|---|---|---|---|
| v6 minus IGLA | -2.82 | -2.93 to -2.71 | -0.0112 | -0.0123 to -0.0100 | 0 / 35 |
| phase_soni_v3 minus IGLA | -2.94 | -3.04 to -2.84 | -0.0069 | -0.0081 to -0.0057 | 0 / 75 |
| phase_soni_v3 minus v6 | -0.12 | -0.15 to -0.09 | +0.0043 | +0.0036 to +0.0050 | 135 / 344 |

## Brightness, matched, original resized like the pictures (added after the first run)

| Version | PSNR (dB) | 95% interval | SSIM | 95% interval |
|---|---|---|---|---|
| original as a picture | 45.68 | 45.43 to 45.93 | 0.9919 | 0.9912 to 0.9925 |
| IGLA | 41.18 | 40.85 to 41.51 | 0.9810 | 0.9797 to 0.9823 |
| v6 | 34.19 | 33.95 to 34.43 | 0.9699 | 0.9687 to 0.9712 |
| phase_soni_v3 | 34.13 | 33.88 to 34.38 | 0.9746 | 0.9736 to 0.9755 |

| Difference, same images | PSNR (dB) | 95% interval | SSIM | 95% interval | Images where the first has higher PSNR / SSIM |
|---|---|---|---|---|---|
| v6 minus IGLA | -6.99 | -7.21 to -6.77 | -0.0111 | -0.0123 to -0.0098 | 0 / 37 |
| phase_soni_v3 minus IGLA | -7.05 | -7.28 to -6.82 | -0.0065 | -0.0079 to -0.0051 | 1 / 79 |
| phase_soni_v3 minus v6 | -0.06 | -0.10 to -0.02 | +0.0046 | +0.0039 to +0.0054 | 165 / 356 |

## Brightness, not matched

| Version | PSNR (dB) | 95% interval | SSIM | 95% interval |
|---|---|---|---|---|
| original as a picture | 33.85 | 33.49 to 34.22 | 0.9799 | 0.9787 to 0.9811 |
| IGLA | 25.19 | 24.72 to 25.64 | 0.9639 | 0.9620 to 0.9657 |
| v6 | 24.01 | 23.54 to 24.47 | 0.9513 | 0.9498 to 0.9527 |
| phase_soni_v3 | 25.98 | 25.52 to 26.44 | 0.9600 | 0.9583 to 0.9616 |

| Difference, same images | PSNR (dB) | 95% interval | SSIM | 95% interval | Images where the first has higher PSNR / SSIM |
|---|---|---|---|---|---|
| v6 minus IGLA | -1.18 | -1.34 to -1.01 | -0.0126 | -0.0140 to -0.0111 | 86 / 33 |
| phase_soni_v3 minus IGLA | +0.79 | +0.48 to +1.12 | -0.0039 | -0.0060 to -0.0018 | 227 / 122 |
| phase_soni_v3 minus v6 | +1.97 | +1.65 to +2.31 | +0.0087 | +0.0073 to +0.0101 | 277 / 317 |

## Decibel pictures as drawn

| Version | PSNR (dB) | 95% interval | SSIM | 95% interval |
|---|---|---|---|---|
| original as a picture | 58.50 | 58.40 to 58.59 | 0.9989 | 0.9987 to 0.9991 |
| IGLA | 35.79 | 35.23 to 36.33 | 0.9867 | 0.9837 to 0.9894 |
| v6 | 34.34 | 33.84 to 34.82 | 0.9798 | 0.9771 to 0.9823 |
| phase_soni_v3 | 35.84 | 35.29 to 36.40 | 0.9779 | 0.9743 to 0.9811 |

| Difference, same images | PSNR (dB) | 95% interval | SSIM | 95% interval | Images where the first has higher PSNR / SSIM |
|---|---|---|---|---|---|
| v6 minus IGLA | -1.45 | -1.61 to -1.29 | -0.0069 | -0.0074 to -0.0063 | 53 / 16 |
| phase_soni_v3 minus IGLA | +0.06 | -0.19 to +0.32 | -0.0088 | -0.0099 to -0.0079 | 208 / 11 |
| phase_soni_v3 minus v6 | +1.50 | +1.27 to +1.76 | -0.0020 | -0.0033 to -0.0008 | 305 / 234 |

## By class, main result (PSNR / SSIM)

| Version | Bus | Car | Truck | motorcycle |
|---|---|---|---|---|
| IGLA | 35.20 / 0.9774 | 35.57 / 0.9749 | 35.92 / 0.9774 | 33.36 / 0.9758 |
| v6 | 32.02 / 0.9644 | 33.02 / 0.9668 | 32.75 / 0.9646 | 31.01 / 0.9651 |
| phase_soni_v3 | 31.97 / 0.9690 | 32.86 / 0.9722 | 32.65 / 0.9694 | 30.84 / 0.9673 |

## By fold, main result (PSNR / SSIM)

| Version | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| IGLA | 34.63 / 0.9760 | 34.91 / 0.9775 | 35.00 / 0.9755 | 35.25 / 0.9761 | 35.31 / 0.9768 |
| v6 | 31.76 / 0.9636 | 32.15 / 0.9663 | 32.20 / 0.9664 | 32.45 / 0.9640 | 32.47 / 0.9659 |
| phase_soni_v3 | 31.56 / 0.9677 | 32.06 / 0.9702 | 32.09 / 0.9706 | 32.43 / 0.9681 | 32.30 / 0.9708 |
