"""E005 baseline: the same models as classify_audio.py, given the original image columns, with no sound involved.

    python experiments/E005/image_baseline.py features        image -> 64 brightness values x 128 columns
    python experiments/E005/image_baseline.py run --model B   one model (A, B or B_shuffled); they can run at the same time
    python experiments/E005/image_baseline.py report          compares with the audio results

Models, training, folds and seeds come from classify_audio.py, which is not changed.
"""
import argparse, time
import numpy as np
import classify_audio as ca                      # first: it sets the thread limits and paths
from sklearn.metrics import confusion_matrix, f1_score

NAME = "original_image"
AUDIO_RESULTS, AUDIO_FEATURES = ca.RESULTS, ca.OUT / "features.npz"
ca.RESULTS = ca.ROOT / "experiments" / "E005" / "results_image_baseline"
ca.OUT = ca.ROOT / "data" / "E005_ImageBaseline"


def image_features(magnitude):
    """The same measurements as classify_audio.audio_features, on the image that IGLA turns into sound.
    Its 513 rows are IGLA's 513 frequencies, so the 64 bands are the same ones."""
    power = magnitude.astype(np.float64) ** 2
    hz = np.linspace(0, ca.SR / 2, len(power))
    band = np.minimum((hz / hz[-1] * ca.BANDS).astype(int), ca.BANDS - 1)
    energy = np.stack([power[band == b].mean(0) for b in range(ca.BANDS)])
    db = 10 * np.log10(np.maximum(energy, energy.max() * 1e-8))
    p = power + power.max() * 1e-8
    share = p / p.sum(0)
    centroid = (share * hz[:, None]).sum(0)
    bandwidth = np.sqrt((share * (hz[:, None] - centroid) ** 2).sum(0))
    flatness = np.exp(np.log(p).mean(0)) / p.mean(0)
    per_frame = np.stack([10 * np.log10(p.mean(0)), centroid, bandwidth, flatness])
    assert db.shape == (ca.BANDS, ca.FRAMES) and np.isfinite(db).all() and np.isfinite(per_frame).all()
    return db.astype(np.float32), np.concatenate([per_frame.mean(1), per_frame.std(1)]).astype(np.float32)


def features():
    from phase_soni_v3 import image_to_linear
    ca.must_be_new(ca.OUT)
    rows, fold, _ = ca.load_rows()
    made = [image_features(image_to_linear(r["path"])[0]) for r in rows]
    bands = np.stack([b for b, _ in made])
    with np.load(AUDIO_FEATURES) as d:           # each audio clip should look like its own image
        audio = {"IGLA": d["IGLA_bands"], "phase_soni_v3": d["phase_soni_v3_bands"][fold, np.arange(len(rows))]}
    for v, a in audio.items():
        own = np.mean([np.corrcoef(x.ravel(), y.ravel())[0, 1] for x, y in zip(bands, a)])
        other = np.mean([np.corrcoef(x.ravel(), y.ravel())[0, 1] for x, y in zip(bands, np.roll(a, 1, 0))])
        ca.log(f"correlation of image features with {v} audio features: same image {own:.3f}, another image {other:.3f}")
    ca.OUT.mkdir(parents=True)
    np.savez(ca.OUT / "features.npz", **{f"{NAME}_bands": bands, f"{NAME}_clip": np.stack([c for _, c in made])})


def report():
    ca.must_be_new(ca.RESULTS / "RESULTS.md")
    _, _, label = ca.load_rows()
    prob, train_acc = {}, {}
    for v, folder in ((NAME, ca.RESULTS), ("IGLA", AUDIO_RESULTS), ("phase_soni_v3", AUDIO_RESULTS)):
        for m in ca.MODELS:
            with np.load(folder / "parts" / f"{v}__{m}.npz") as d:
                assert (d["label"] == label).all()
                prob[v, m], train_acc[v, m] = d["prob"], float(d["train_acc"])
    right = {key: (p.argmax(2) == label).mean(0) for key, p in prob.items()}
    boot = np.random.default_rng(42).integers(0, len(label), (10000, len(label)))

    def interval(x):
        lo, hi = np.percentile(100 * x[boot].mean(1), [2.5, 97.5])
        return 100 * x.mean(), lo, hi

    lines = ["# E005 baseline: the same models on the original image, without sound", "",
             "Same 395 images, folds, seeds, models and training as `experiments/E005/results/RESULTS.md`. "
             "Brackets: 95% bootstrap interval over images.", "",
             "| Input | Model | Accuracy | By seed | Macro F1 | " + " | ".join(f"F1 {c}" for c in ca.CLASSES) + " | On training images |",
             "|---" * 10 + "|"]
    for m in ca.MODELS:
        for v in (NAME, "IGLA", "phase_soni_v3"):
            guess = prob[v, m].argmax(2)
            f1 = np.mean([f1_score(label, g, average=None) for g in guess], 0)
            a, lo, hi = interval(right[v, m])
            lines.append(f"| {v} | {m} | {a:.1f}% ({lo:.1f} to {hi:.1f}) | " + ", ".join(f"{100 * (g == label).mean():.1f}" for g in guess)
                         + f" | {f1.mean():.3f} | " + " | ".join(f"{x:.3f}" for x in f1) + f" | {100 * train_acc[v, m]:.1f}% |")
    lines += ["", "## Audio minus original image (points)", "", "| Model | IGLA | phase_soni_v3 |", "|---|---|---|"]
    for m in ca.MODELS:
        cells = ["{:+.1f} ({:+.1f} to {:+.1f})".format(*interval(right[v, m] - right[NAME, m])) for v in ("IGLA", "phase_soni_v3")]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    cm = np.mean([confusion_matrix(label, g) for g in prob[NAME, "B"].argmax(2)], 0)
    lines += ["", "## Confusion, original image, model B (images, averaged over seeds)", "",
              "| True class | " + " | ".join(f"said {c}" for c in ca.CLASSES) + " |", "|---" * 5 + "|"]
    lines += [f"| {c} | " + " | ".join(f"{x:.1f}" for x in row) + " |" for c, row in zip(ca.CLASSES, cm)] + [""]
    (ca.RESULTS / "RESULTS.md").write_text("\n".join(lines), encoding="utf8")
    ca.log("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["features", "run", "report"])
    ap.add_argument("--model", choices=ca.MODELS)
    args = ap.parse_args()
    if args.stage == "run" and not args.model:
        ap.error("run needs --model")
    ca.log_file = ca.ROOT / "logs" / f"E005_image_baseline_{args.stage}{'_' + args.model if args.stage == 'run' else ''}.log"
    t0 = time.time()
    if args.stage == "run":
        ca.run(NAME, args.model)
    else:
        {"features": features, "report": report}[args.stage]()
    ca.log(f"DONE in {time.time() - t0:.0f} s")
