"""Compares phase_soni_v2 and random_phase (E002) with IGLA and v6 (E001) on the same images.
    python experiments/E002/report.py
"""
import csv, json, sys
from pathlib import Path
import cv2, matplotlib, numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.stdout.reconfigure(encoding="utf8")

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/E002/results"
E001, E002 = ROOT / "data/E001_4Class", ROOT / "data/E002_PhaseNet"
DATA = {"IGLA": E001, "v6": E001, "phase_soni_v2": E002, "random_phase": E002}

pred = {}
for f in [ROOT / "experiments/E001/results/predictions.csv", *RES.glob("resnet_*/predictions.csv")]:
    for p in csv.DictReader(open(f)):
        if p["version"] in DATA:
            assert p["seed"] == "42" and (p["version"], p["image"]) not in pred
            pred[p["version"], p["image"]] = (p["fold"], p["true"], p["pred"])
images = sorted({i for _, i in pred})
assert len(pred) == len(DATA) * len(images), "some images have no prediction"
assert all(len({pred[v, i][0] for v in DATA}) == 1 for i in images), "folds differ between versions"
classes = sorted({t for _, t, _ in pred.values()})
hit = {v: np.array([pred[v, i][1] == pred[v, i][2] for i in images], float) for v in DATA}

rec = {(r["version"], r["image"]): r for r in csv.DictReader(open(RES / "reconstruction.csv"))}
quality = {v: {m: np.array([float(rec[v, i][m]) for i in images]) for m in ("spectral_error", "image_correlation")} for v in DATA}
speed = json.load(open(RES / "speed.json"))
boot = np.random.default_rng(42).integers(0, len(images), (10000, len(images)))
ci = lambda x: np.percentile(x[boot].mean(1), [2.5, 97.5])

L = ["# E002 results", "",
     f"{len(images)} images, 5 folds, seed 42. IGLA and v6 come from E001. Intervals are 95% bootstrap over images.", "",
     "| Version | Accuracy | 95% interval | " + " | ".join(classes) + " | Spectral error (lower is better) | Image correlation (higher is better) |",
     "|---" * (5 + len(classes)) + "|"]
for v in DATA:
    lo, hi = 100 * ci(hit[v])
    per = [100 * hit[v][[i.startswith(c + "/") for i in images]].mean() for c in classes]
    L.append(f"| {v} | **{100 * hit[v].mean():.1f}%** | {lo:.1f} to {hi:.1f} | " + " | ".join(f"{x:.0f}%" for x in per)
             + f" | {quality[v]['spectral_error'].mean():.4f} | {quality[v]['image_correlation'].mean():.4f} |")
L += ["", "## Differences on the same images", "",
      "| Comparison | Accuracy (points) | 95% interval | Spectral error | 95% interval | Image correlation | 95% interval |", "|---" * 7 + "|"]
for x, y in [("phase_soni_v2", "v6"), ("phase_soni_v2", "IGLA"), ("phase_soni_v2", "random_phase"), ("v6", "random_phase")]:
    d = 100 * (hit[x] - hit[y]); lo, hi = ci(d)
    line = f"| {x} minus {y} | {d.mean():+.1f} | {lo:+.1f} to {hi:+.1f} |"
    for m in ("spectral_error", "image_correlation"):
        d = quality[x][m] - quality[y][m]; lo, hi = ci(d)
        line += f" {d.mean():+.4f} | {lo:+.4f} to {hi:+.4f} |"
    L.append(line)
L += ["", f"Speed on the same GPU, one image: PhaseNet {speed['phasenet_gpu_ms']:.1f} ms, "
          f"Griffin-Lim (32 iterations) {speed['griffin_lim_32_gpu_ms']:.1f} ms."]
(RES / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf8")
print("\n".join(L))

pick = [next(i for i in images if i.startswith(c + "/")) for c in classes]
fig, ax = plt.subplots(len(pick), len(DATA), figsize=(2.4 * len(DATA), 2.4 * len(pick) + .4))
for i, n in enumerate(pick):
    for j, (v, folder) in enumerate(DATA.items()):
        ax[i, j].imshow(cv2.imread(str(folder / f"sonification_{v}_spectrogram" / f"{n}.png"))[..., ::-1])
        ax[i, j].axis("off")
        if i == 0:
            ax[i, j].set_title(v)
plt.tight_layout()
plt.savefig(RES / "what_resnet_sees.png", dpi=80)
