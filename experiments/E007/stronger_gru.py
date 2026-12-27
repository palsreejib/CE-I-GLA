"""E007: E005's audio classifier with 256 pitches and a larger GRU, 4 classes. Plan: experiments/E007_stronger_gru.md

    python experiments/E007/stronger_gru.py features --input audio       256 pitches (input: audio or image)
    python experiments/E007/stronger_gru.py check                        short test run, saves nothing
    python experiments/E007/stronger_gru.py run --setup large_256 --input phase_soni_v3
    python experiments/E007/stronger_gru.py report

Folds, seeds, training and measurements come from E005, which is not changed. The parts can run at the same time.
"""
import argparse, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "E005"))
import classify_audio as ca                      # first: it sets the thread limits and paths
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score

E005_AUDIO, E005_RESULTS = ca.OUT / "features.npz", ca.RESULTS
E005_IMAGE, E005_IMAGE_RESULTS = ROOT / "data" / "E005_ImageBaseline" / "features.npz", ROOT / "experiments" / "E005" / "results_image_baseline"
OUT, RESULTS = ROOT / "data" / "E007_StrongerGRU", ROOT / "experiments" / "E007" / "results"
INPUTS = ("original_image", "IGLA", "phase_soni_v3")
#  setup        pitches  large GRU
SETUPS = {"small_256": (256, False), "large_64": (64, True), "large_256": (256, True)}


class LargeGRU(ca.AudioGRU):
    """E005's network, width 256 instead of 64, with two GRU layers."""
    def __init__(self):
        super().__init__(width=256)
        self.gru = nn.GRU(256, 256, num_layers=2, dropout=0.3, batch_first=True, bidirectional=True)


SmallGRU = ca.AudioGRU


def augment(x):
    """E005's augmentation; pitch shifts and strips scale with the number of pitches."""
    n, k = len(x), ca.BANDS // 64
    draw = lambda lo, hi: torch.randint(lo, hi, (n, 1), device=x.device)
    band, frame = torch.arange(ca.BANDS, device=x.device)[None], torch.arange(ca.FRAMES, device=x.device)[None]
    x = torch.where(torch.rand(n, 1, 1, device=x.device) < 0.5, x.flip(2), x)
    x = x.gather(1, (band - draw(-2 * k, 2 * k + 1)).clamp(0, ca.BANDS - 1)[:, :, None].expand_as(x))
    t, w = draw(0, ca.FRAMES - 12), draw(0, 13)
    b, h = draw(0, ca.BANDS - 8 * k), draw(0, 8 * k + 1)
    hide = ((frame >= t) & (frame < t + w))[:, None, :] | ((band >= b) & (band < b + h))[:, :, None]
    return x.masked_fill(hide, 0)


def load_features(version, k):
    if ca.BANDS == 64:
        file = E005_IMAGE if version == "original_image" else E005_AUDIO
    else:
        file = OUT / ("image" if version == "original_image" else "audio") / "features.npz"
    with np.load(file) as d:
        bands, clip = d[f"{version}_bands"], d[f"{version}_clip"]
    bands, clip = (bands[k], clip[k]) if version == "phase_soni_v3" else (bands, clip)
    assert bands.shape[1] == ca.BANDS
    return bands, clip


def use(setup):
    ca.BANDS, large = SETUPS[setup]
    ca.AudioGRU = LargeGRU if large else SmallGRU
    ca.augment, ca.load_features = augment, load_features


def features(which):
    ca.BANDS = 256
    folder = OUT / which
    ca.must_be_new(folder)
    OUT.mkdir(exist_ok=True)
    if which == "audio":
        ca.OUT = folder
        ca.features()                            # E005's own function, now with 256 pitches
        old = np.load(E005_AUDIO)
    else:
        import image_baseline as ib              # E005
        ca.OUT = folder
        made = [ib.image_features(m) for m in images()]
        folder.mkdir()
        np.savez(folder / "features.npz", original_image_bands=np.stack([b for b, _ in made]),
                 original_image_clip=np.stack([c for _, c in made]))
        old = np.load(E005_IMAGE)
    new = np.load(folder / "features.npz")       # averaging 4 fine pitches should give back the 64 of E005
    for key in (k for k in new.files if k.endswith("_bands")):
        fine = new[key]
        coarse = 10 * np.log10((10 ** (fine / 10)).reshape(*fine.shape[:-2], 64, 4, 128).mean(-2))
        ca.log(f"{key}: {fine.shape}, correlation with E005's 64 pitches {np.corrcoef(coarse.ravel(), old[key].ravel())[0, 1]:.4f}")


def images():
    from phase_soni_v3 import image_to_linear
    return [image_to_linear(r["path"])[0] for r in ca.load_rows()[0]]


def check():
    rows, fold, label = ca.load_rows()
    for setup in SETUPS:
        use(setup)
        n = sum(p.numel() for p in ca.AudioGRU().parameters())
        for version in INPUTS:
            bands, _ = load_features(version, 0)
            t0 = time.time()
            prob = ca.model_b(bands, label, fold != 0, 42, False, None, epochs=3)[0]
            assert prob.shape == (len(rows), 4) and np.isfinite(prob).all()
        ca.log(f"{setup}: ok, {n} parameters, {(time.time() - t0) / 3:.2f} s per epoch")


def run(setup, version):
    use(setup)
    ca.RESULTS, ca.OUT, ca.RUNS = RESULTS, OUT, ROOT / "runs" / "E007"
    ca.run(version, setup)


def report():
    ca.must_be_new(RESULTS / "RESULTS.md")
    _, _, label = ca.load_rows()
    guess, seen = {}, {}
    for setup in ("small_64", *SETUPS):
        for v in INPUTS:
            folder = RESULTS if setup != "small_64" else E005_IMAGE_RESULTS if v == "original_image" else E005_RESULTS
            with np.load(folder / "parts" / f"{v}__{'B' if setup == 'small_64' else setup}.npz") as d:
                assert (d["label"] == label).all() and d["prob"].shape == (3, len(label), 4)
                guess[setup, v], seen[setup, v] = d["prob"].argmax(2), float(d["train_acc"])
    right = {key: (g == label).mean(0) for key, g in guess.items()}
    boot = np.random.default_rng(42).integers(0, len(label), (10000, len(label)))

    def interval(x):
        lo, hi = np.percentile(100 * x[boot].mean(1), [2.5, 97.5])
        return 100 * x.mean(), lo, hi

    diff = lambda a, b: "{:+.1f} ({:+.1f} to {:+.1f})".format(*interval(right[a] - right[b]))
    setups = ("small_64", *SETUPS)
    lines = ["# E007 results: finer pitches and a larger GRU, 4 vehicle classes", "",
             "Plan: `experiments/E007_stronger_gru.md`. 395 images, 5 folds, 3 seeds. `small_64` is E005. "
             "Brackets: 95% bootstrap interval over images.", "",
             "| Setup | Input | Accuracy | By seed | Macro F1 | " + " | ".join(f"F1 {c}" for c in ca.CLASSES) + " | On training clips |",
             "|---" * 10 + "|"]
    for s in setups:
        for v in INPUTS:
            f1 = np.mean([f1_score(label, g, average=None) for g in guess[s, v]], 0)
            lines.append(f"| {s} | {v} | " + "{:.1f}% ({:.1f} to {:.1f}) | ".format(*interval(right[s, v]))
                         + ", ".join(f"{100 * (g == label).mean():.1f}" for g in guess[s, v]) + f" | {f1.mean():.3f} | "
                         + " | ".join(f"{x:.3f}" for x in f1) + f" | {100 * seen[s, v]:.1f}% |")
    lines += ["", "## Does the sound keep up? (points, same images)", "",
              "| Setup | phase_soni_v3 minus image | IGLA minus image | phase_soni_v3 minus IGLA |", "|---|---|---|---|"]
    for s in setups:
        lines.append(f"| {s} | {diff((s, 'phase_soni_v3'), (s, 'original_image'))} | {diff((s, 'IGLA'), (s, 'original_image'))} | "
                     f"{diff((s, 'phase_soni_v3'), (s, 'IGLA'))} |")
    lines += ["", "## Does the stronger model help? (points, minus small_64)", "", "| Setup | " + " | ".join(INPUTS) + " |", "|---" * 4 + "|"]
    for s in SETUPS:
        lines.append(f"| {s} | " + " | ".join(diff((s, v), ("small_64", v)) for v in INPUTS) + " |")
    cm = np.mean([confusion_matrix(label, g) for g in guess["large_256", "phase_soni_v3"]], 0)
    lines += ["", "## Confusion, phase_soni_v3, large_256 (clips, averaged over seeds)", "",
              "| True class | " + " | ".join(f"said {c}" for c in ca.CLASSES) + " |", "|---" * 5 + "|"]
    lines += [f"| {c} | " + " | ".join(f"{x:.1f}" for x in row) + " |" for c, row in zip(ca.CLASSES, cm)]
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    ca.log("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["features", "check", "run", "report"])
    ap.add_argument("--setup", choices=list(SETUPS))
    ap.add_argument("--input", choices=["audio", "image", *INPUTS])
    args = ap.parse_args()
    if args.stage == "features" and args.input not in ("audio", "image"):
        ap.error("features needs --input audio or image")
    if args.stage == "run" and not (args.setup and args.input in INPUTS):
        ap.error("run needs --setup and --input")
    tag = {"features": f"_{args.input}", "run": f"_{args.setup}_{args.input}"}.get(args.stage, "")
    ca.log_file = ROOT / "logs" / f"E007_{args.stage}{tag}.log"
    t0 = time.time()
    if args.stage == "features":
        features(args.input)
    elif args.stage == "run":
        run(args.setup, args.input)
    else:
        {"check": check, "report": report}[args.stage]()
    ca.log(f"DONE in {time.time() - t0:.0f} s")
