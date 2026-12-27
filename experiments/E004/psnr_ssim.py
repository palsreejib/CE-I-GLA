"""E004: PSNR and SSIM of the saved spectrogram pictures against the original images.
    python experiments/E004/psnr_ssim.py
Plan: experiments/E004_psnr_ssim.md. Reads existing pictures only.
"""
import csv, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, matplotlib, numpy as np
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/E004/results"
E001, E003 = ROOT / "data/E001_4Class", ROOT / "data/E003_PhaseNet"
DATA = {"IGLA": E001, "v6": E001, "phase_soni_v3": E003}
LIMIT = "original as a picture"
VIEWS = {"matched": "Brightness, matched (main result)", "same": "Brightness, matched, original resized like the pictures (added after the first run)",
         "raw": "Brightness, not matched", "db": "Decibel pictures as drawn"}

LUT = (matplotlib.colormaps["magma"](np.arange(256))[:, :3] * 255).round().astype(int)
CODE = np.full(1 << 24, -1, np.int16)
CODE[LUT @ [65536, 256, 1]] = np.arange(256)


def to_224(x):
    """The two resizing steps of save_spectrogram in sonification/controller.py."""
    x = cv2.resize(x, (x.shape[1], 224), interpolation=cv2.INTER_AREA)
    return cv2.resize(x, (224, 224), interpolation=cv2.INTER_LINEAR).clip(0, 1)


def picture_to_level(png):
    """Magma picture -> 0..1, where 0 is -80 dB and 1 is 0 dB. Fails on any colour that is not in magma."""
    code = CODE[cv2.imread(str(png))[..., ::-1].astype(int) @ [65536, 256, 1]]
    assert code.shape == (224, 224) and code.min() >= 0, png
    return (code + 0.5) / 256


def brightness(level):
    return 10 ** ((level * 80 - 80) / 20)


def psnr(ref, x):
    return 10 * np.log10(1 / np.mean((ref - x) ** 2))


def ssim(a, b):
    blur = lambda z: gaussian_filter(z, 1.5, truncate=3.5)          # 11 x 11 window
    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma ** 2, blur(b * b) - mb ** 2, blur(a * b) - ma * mb
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = (2 * ma * mb + c1) * (2 * cov + c2) / ((ma ** 2 + mb ** 2 + c1) * (va + vb + c2))
    return s[5:-5, 5:-5].mean()                                      # skip the edges, where the window sticks out


def score(r):
    """All scores for one image."""
    name = f"{r['cls']}/{r['stem']}"
    gray = cv2.resize(cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE), (128, 513)).astype(float)
    gray /= gray.max()
    ref = to_224(gray)
    ref_db = to_224((20 * np.log10(gray + 1e-7) + 80).clip(0) / 80)
    ref_same = brightness(ref_db)
    levels = {LIMIT: (np.minimum((ref_db * 256).astype(int), 255) + 0.5) / 256}
    for v, base in DATA.items():
        levels[v] = picture_to_level(base / f"sonification_{v}_spectrogram" / f"{name}.png")
    match = lambda a, x: (x * (a * x).sum() / (x ** 2).sum()).clip(0, 1)
    out = {}
    for v, level in levels.items():
        raw = brightness(level)
        for view, a, b in (("matched", ref, match(ref, raw)), ("same", ref_same, match(ref_same, raw)), ("raw", ref, raw), ("db", ref_db, level)):
            out[view, v] = (psnr(a, b), ssim(a, b), b)
    return name, ref, out


def main():
    if RES.exists():
        sys.exit(f"{RES} already exists; nothing is overwritten.")
    x = np.random.default_rng(0).random((224, 224))
    assert abs(ssim(x, x) - 1) < 1e-9 and abs(psnr(np.zeros(4), np.full(4, 0.1)) - 20) < 1e-9

    with open(E001 / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    classes = sorted({r["cls"] for r in rows})
    names = [LIMIT, *DATA]
    scores, table, show = {}, [], {}
    with ProcessPoolExecutor(8) as pool:
        results = list(pool.map(score, rows, chunksize=10))
    for r, (name, ref, out) in zip(rows, results):
        for (view, v), (p, s, pic) in out.items():
            scores.setdefault((view, v), []).append((p, s))
            table.append(dict(view=view, version=v, image=name, psnr=p, ssim=s))
            if view == "matched" and v != LIMIT and (r["cls"], v) not in show:
                show[r["cls"], "original"] = (ref, name)
                show[r["cls"], v] = (pic, f"{p:.1f} dB, SSIM {s:.3f}")
    scores = {k: np.array(x) for k, x in scores.items()}

    boot = np.random.default_rng(42).integers(0, len(rows), (10000, len(rows)))
    ci = lambda d: np.percentile(d[boot].mean(1), [2.5, 97.5])
    L = ["# E004 results", "", f"{len(rows)} images, saved spectrogram pictures against the original images. Higher is better for both. "
         "Intervals are 95% bootstrap over images. Plan: `experiments/E004_psnr_ssim.md`"]
    for view, title in VIEWS.items():
        L += ["", f"## {title}", "", "| Version | PSNR (dB) | 95% interval | SSIM | 95% interval |", "|---|---|---|---|---|"]
        for v in names:
            q = scores[view, v]; (a, b), (c, d) = ci(q[:, 0]), ci(q[:, 1])
            L.append(f"| {v} | {q[:, 0].mean():.2f} | {a:.2f} to {b:.2f} | {q[:, 1].mean():.4f} | {c:.4f} to {d:.4f} |")
        L += ["", "| Difference, same images | PSNR (dB) | 95% interval | SSIM | 95% interval | Images where the first has higher PSNR / SSIM |", "|---" * 6 + "|"]
        for m, n in (("v6", "IGLA"), ("phase_soni_v3", "IGLA"), ("phase_soni_v3", "v6")):
            q = scores[view, m] - scores[view, n]; (a, b), (c, d) = ci(q[:, 0]), ci(q[:, 1])
            L.append(f"| {m} minus {n} | {q[:, 0].mean():+.2f} | {a:+.2f} to {b:+.2f} | {q[:, 1].mean():+.4f} | {c:+.4f} to {d:+.4f} "
                     f"| {(q[:, 0] > 0).sum()} / {(q[:, 1] > 0).sum()} |")
    for i, (what, unit) in enumerate((("class", ""), ("fold", "fold "))):
        groups = classes if what == "class" else sorted({r["fold"] for r in rows})
        L += ["", f"## By {what}, main result (PSNR / SSIM)", "", "| Version | " + " | ".join(unit + g for g in groups) + " |", "|---" * (len(groups) + 1) + "|"]
        for v in DATA:
            cells = [scores["matched", v][[r["cls" if what == "class" else "fold"] == g for r in rows]].mean(0) for g in groups]
            L.append(f"| {v} | " + " | ".join(f"{p:.2f} / {s:.4f}" for p, s in cells) + " |")

    RES.mkdir(parents=True)
    with open(RES / "psnr_ssim.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(table[0])); w.writeheader(); w.writerows(table)
    (RES / "RESULTS.md").write_text("\n".join(L) + "\n", encoding="utf8")
    cols = ["original", *DATA]
    fig, ax = plt.subplots(len(classes), len(cols), figsize=(2.6 * len(cols), 2.8 * len(classes)))
    for i, c in enumerate(classes):
        for j, v in enumerate(cols):
            pic, text = show[c, v]
            ax[i, j].imshow(pic, cmap="gray", vmin=0, vmax=1); ax[i, j].axis("off")
            ax[i, j].set_title(f"{v}\n{text}", fontsize=9)
    plt.tight_layout(); plt.savefig(RES / "original_vs_recovered.png", dpi=110)
    print("\n".join(L), "\nDONE", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
