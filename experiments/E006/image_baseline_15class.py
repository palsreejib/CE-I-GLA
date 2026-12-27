"""E006 baseline: the same GRU on the original ball images, with no sound involved.

    python experiments/E006/image_baseline_15class.py features
    python experiments/E006/image_baseline_15class.py run --size all --seed 42   (size: 79 or all; can run at the same time)
    python experiments/E006/image_baseline_15class.py report

Images, training sets, GRU and seeds come from classify_15class.py; the image measurements from E005/image_baseline.py.
"""
import argparse, time
from concurrent.futures import ProcessPoolExecutor
import classify_15class as c15                   # first: it sets the thread limits and paths
import classify_audio as ca
import numpy as np
from image_baseline import image_features        # E005
from sklearn.metrics import confusion_matrix, f1_score

SIZES = ("79", "all")
AUDIO_OUT, AUDIO_RESULTS = c15.OUT, c15.RESULTS
OUT = c15.ROOT / "data" / "E006_ImageBaseline"
RESULTS = c15.ROOT / "experiments" / "E006" / "results_image_baseline"


def one_image(path):
    from phase_soni_v3 import image_to_linear
    return image_features(image_to_linear(path)[0])[0]


def features():
    ca.must_be_new(OUT)
    rows = c15.load_rows()
    audio = c15.load_features()[0]
    with ProcessPoolExecutor(6) as pool:
        bands = np.stack(list(pool.map(one_image, [r["path"] for r in rows], chunksize=64)))
    match = lambda a, b: np.array([np.corrcoef(x.ravel(), y.ravel())[0, 1] for x, y in zip(a, b)])
    own, other = match(bands, audio), match(bands, np.roll(audio, 1, 0))
    ca.log(f"{len(rows)} images. Correlation with the audio features: same image {np.nanmean(own):.3f} "
           f"(lowest {np.nanmin(own):.3f}), another image {np.nanmean(other):.3f}")
    OUT.mkdir(parents=True)
    np.save(OUT / "bands.npy", bands)


def run(size, seed):
    _, label, train, errors = c15.load_features()
    bands = np.load(OUT / "bands.npy")
    c15.load_features = lambda: (bands, label, train, errors)            # the only change: image instead of audio
    c15.OUT, c15.RESULTS, ca.RUNS = OUT, RESULTS, c15.ROOT / "runs" / "E006_image_baseline"
    c15.run(size, seed)


def report():
    ca.must_be_new(RESULTS / "RESULTS.md")
    _, label, train, _ = c15.load_features()
    label = label[~train]
    boot = np.random.default_rng(42).integers(0, len(label), (10000, len(label)))

    def interval(x):
        lo, hi = np.percentile(100 * x[boot].mean(1), [2.5, 97.5])
        return 100 * x.mean(), lo, hi

    lines = ["# E006 baseline: the same GRU on the original ball images, without sound", "",
             f"Same images, training sets, seeds and GRU as `experiments/E006/results/RESULTS.md`. {len(label)} test images, "
             "3 seeds. Brackets: 95% bootstrap interval over test images.", "",
             "| Per class | Input | Test accuracy | By seed | Macro F1 | On training images |", "|---" * 6 + "|"]
    right, guesses = {}, {}
    for size in SIZES:
        for name, folder in (("original image", RESULTS), ("phase_soni_v3 audio", AUDIO_RESULTS)):
            guess, seen = [], []
            for seed in c15.SEEDS:
                with np.load(folder / "parts" / f"{size}_seed{seed}.npz") as d:
                    assert (d["label"] == label).all()
                    guess.append(d["prob"].argmax(1)); seen.append(float(d["train_acc"]))
            guesses[size, name], right[size, name] = guess, (np.stack(guess) == label).mean(0)
            a, lo, hi = interval(right[size, name])
            lines.append(f"| {size} | {name} | {a:.1f}% ({lo:.1f} to {hi:.1f}) | "
                         + ", ".join(f"{100 * (g == label).mean():.1f}" for g in guess)
                         + f" | {np.mean([f1_score(label, g, average='macro') for g in guess]):.3f} | {100 * np.mean(seen):.1f}% |")
    lines += ["", "## Audio minus original image (points)", "", "| Per class | Difference |", "|---|---|"]
    for size in SIZES:
        lines.append("| {} | {:+.1f} ({:+.1f} to {:+.1f}) |".format(
            size, *interval(right[size, "phase_soni_v3 audio"] - right[size, "original image"])))
    found = {n: np.mean([confusion_matrix(label, g).diagonal() for g in guesses["all", n]], 0) / np.bincount(label)
             for n in ("original image", "phase_soni_v3 audio")}
    lines += ["", "## Recognised by class, trained on all", "", "| Class | Original image | phase_soni_v3 audio |", "|---|---|---|"]
    for c in np.argsort(-found["original image"]):
        lines.append(f"| {c15.CLASSES[c]} | " + " | ".join(f"{100 * f[c]:.0f}%" for f in found.values()) + " |")
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    ca.log("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["features", "run", "report"])
    ap.add_argument("--size", choices=SIZES)
    ap.add_argument("--seed", type=int, choices=c15.SEEDS)
    args = ap.parse_args()
    if args.stage == "run" and not (args.size and args.seed):
        ap.error("run needs --size and --seed")
    tag = f"_{args.size}_seed{args.seed}" if args.stage == "run" else ""
    ca.log_file = c15.ROOT / "logs" / f"E006_image_baseline_{args.stage}{tag}.log"
    t0 = time.time()
    if args.stage == "run":
        run(args.size, args.seed)
    else:
        {"features": features, "report": report}[args.stage]()
    ca.log(f"DONE in {time.time() - t0:.0f} s")
