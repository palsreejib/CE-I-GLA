"""Turns the ResNet predictions into tables, and checks how much audio energy is in 1-4 kHz.
    python experiments/E001/report.py --data data/E001_4Class --results experiments/E001/results
"""
import argparse, csv, sys
from pathlib import Path
import cv2, matplotlib, numpy as np, soundfile as sf
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding="utf8")

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--results", required=True)
a = ap.parse_args()
data, res = Path(a.data), Path(a.results)

P = list(csv.DictReader(open(res / "predictions.csv")))
versions = list(dict.fromkeys(p["version"] for p in P))
classes = sorted({p["true"] for p in P})
images = sorted({p["image"] for p in P})
idx = {n: i for i, n in enumerate(images)}
seeds = sorted({p["seed"] for p in P})
hit = {v: np.full((len(images), len(seeds)), np.nan) for v in versions}
conf = {v: np.zeros((len(classes), len(classes))) for v in versions}
for p in P:
    hit[p["version"]][idx[p["image"]], seeds.index(p["seed"])] = p["true"] == p["pred"]
    conf[p["version"]][classes.index(p["true"]), classes.index(p["pred"])] += 1 / len(seeds)
assert not any(np.isnan(h).any() for h in hit.values()), "some images have no prediction"
boot = np.random.default_rng(42).integers(0, len(images), (10000, len(images)))


def ci(x):
    return np.percentile(x[boot].mean(1), [2.5, 97.5]) * 100


def energy_in_band(v):
    out = []
    for n in images:
        y, sr = sf.read(data / f"sonification_{v}_audio" / f"{n}.wav")
        p = np.abs(np.fft.rfft(y)) ** 2
        f = np.fft.rfftfreq(len(y), 1 / sr)
        out.append(p[(f >= 1000) & (f <= 4000)].sum() / p.sum())
    return 100 * np.mean(out)


L = ["# E001 results", "",
     f"{len(images)} images, each tested once per seed (5 folds, seeds {', '.join(seeds)}). "
     "Accuracy after the final epoch. Chance is 25%. Intervals are 95% bootstrap over images.", "",
     "| Version | Accuracy | 95% interval | " + " | ".join(classes) + " | Energy in 1–4 kHz |",
     "|---" * (4 + len(classes)) + "|"]
for v in versions:
    h = hit[v].mean(1)
    lo, hi = ci(h)
    per = [100 * h[[i for n, i in idx.items() if n.startswith(c + "/")]].mean() for c in classes]
    L.append(f"| {v} | **{100 * h.mean():.1f}%** | {lo:.1f} to {hi:.1f} | "
             + " | ".join(f"{x:.0f}%" for x in per) + f" | {energy_in_band(v):.1f}% |")
L += ["", "Per seed: " + "; ".join(f"{v} " + ", ".join(f"{100 * x:.1f}%" for x in hit[v].mean(0)) for v in versions),
      "", "## Differences on the same images (percentage points)", "",
      "| Comparison | Difference | 95% interval |", "|---|---|---|"]
for x, y, why in [("v6_8192", "v5", "H1: linear vs log, same n_fft"), ("v6", "IGLA", "H2: v6 vs original"),
                  ("v5", "v3", "H3: v5 vs v3"), ("v6", "v5", "v6 vs v5"), ("v6", "v3", "v6 vs v3"),
                  ("v6_8192", "IGLA", "v6_8192 vs original"), ("v6", "v6_8192", "v6 at 4096 vs 8192")]:
    if x in hit and y in hit:
        d = hit[x].mean(1) - hit[y].mean(1)
        lo, hi = ci(d)
        L.append(f"| {why} | {100 * d.mean():+.1f} | {lo:+.1f} to {hi:+.1f} |")
L += ["", "## Confusion matrices (rows = true class, averaged over seeds)"]
for v in versions:
    L += ["", f"**{v}**", "", "| | " + " | ".join(classes) + " |", "|---" * (len(classes) + 1) + "|"]
    L += [f"| {c} | " + " | ".join(f"{x:.1f}" for x in conf[v][i]) + " |" for i, c in enumerate(classes)]
(res / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf8")
print("\n".join(L))

pick = [next(n for n in images if n.startswith(c + "/")) for c in classes]
fig, ax = plt.subplots(len(pick), len(versions), figsize=(2.4 * len(versions), 2.4 * len(pick) + .4), squeeze=False)
for i, n in enumerate(pick):
    for j, v in enumerate(versions):
        ax[i, j].imshow(cv2.imread(str(data / f"sonification_{v}_spectrogram" / f"{n}.png"))[..., ::-1])
        ax[i, j].axis("off")
        if i == 0:
            ax[i, j].set_title(v)
plt.tight_layout()
plt.savefig(res / "what_resnet_sees.png", dpi=80)
