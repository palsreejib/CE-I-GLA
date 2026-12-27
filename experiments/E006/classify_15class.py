"""E006: the E005 audio classifier on the 15-class dataset, with growing amounts of data.
Plan: experiments/E006_15class_audio.md

    python experiments/E006/classify_15class.py list                     images used, exact duplicates dropped
    python experiments/E006/classify_15class.py sonify --part 0          part 0..4 of the images -> audio and features
    python experiments/E006/classify_15class.py run --size 79 --seed 42  one training (size: clips per class, or all)
    python experiments/E006/classify_15class.py report

Parts and trainings are independent and can run at the same time.
The sonification and the GRU come from phase_soni_v3.py and E005/classify_audio.py, which are not changed.
"""
import argparse, csv, hashlib, sys, time
from collections import defaultdict
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "E005"))
import classify_audio as ca                      # first: it sets the thread limits and paths
import numpy as np
import soundfile as sf
import torch
from sklearn.metrics import confusion_matrix, f1_score

DATASET = Path(r"D:\Documents\Iquisitionis\103\sportsball")
CLASSES = sorted(d.name for d in (DATASET / "train").iterdir() if d.is_dir() and not d.name.startswith("."))
ca.CLASSES = CLASSES                             # the GRU gets one output per class
OUT = ROOT / "data" / "E006_15Class"
RESULTS = ROOT / "experiments" / "E006" / "results"
PARTS, SIZES, SEEDS, NETWORK = 5, ("20", "79", "158", "316", "all"), (42, 43, 44), 0


def list_images():
    ca.must_be_new(OUT)
    copies = defaultdict(list)
    for split in ("test", "train"):              # test first, so the test copy of a duplicate is kept
        for c in CLASSES:
            for f in sorted((DATASET / split / c).glob("*.jpg")):
                copies[hashlib.md5(f.read_bytes()).hexdigest()].append(dict(split=split, cls=c, stem=f.stem, path=str(f)))
    rows, conflict = [], 0
    for same in copies.values():
        if len({r["cls"] for r in same}) > 1:
            conflict += len(same)
        else:
            rows.append(same[0])
    total = sum(map(len, copies.values()))
    crossing = sum(len({r["split"] for r in same}) > 1 for same in copies.values())
    rows.sort(key=lambda r: (r["split"], r["cls"], r["stem"]))
    OUT.mkdir(parents=True)
    with open(OUT / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["split", "cls", "stem", "path"]); w.writeheader(); w.writerows(rows)
    ca.log(f"{total} images, {total - len(rows)} dropped as exact copies ({conflict} of them with different labels); "
           f"{crossing} images were in both train and test")
    for s in ("train", "test"):
        n = [sum(r["split"] == s and r["cls"] == c for r in rows) for c in CLASSES]
        ca.log(f"{s}: {sum(n)} images, " + ", ".join(f"{c} {x}" for c, x in zip(CLASSES, n)))


def load_rows():
    with open(OUT / "manifest.csv", newline="") as f:
        return list(csv.DictReader(f))


def sonify(part):
    from phase_soni_v3 import image_to_linear, reconstruct, spectral_error
    from sonification.sonification_v6 import frequency_remap_linear
    from unet import PhaseNet, N_FFT, BAND_LO, BAND_HI
    part_file = OUT / "features" / f"part{part}.npz"
    ca.must_be_new(part_file)
    part_file.parent.mkdir(exist_ok=True)
    rows = load_rows()
    index = np.arange(part, len(rows), PARTS)
    model = PhaseNet().to(ca.dev)
    model.load_state_dict(torch.load(ROOT / "PhaseNet" / "phase_soni_v3_models" / f"fold{NETWORK}.pt",
                                     map_location=ca.dev, weights_only=True))
    bands, errors = [], []
    for done in range(0, len(index), 32):
        batch = [rows[i] for i in index[done:done + 32]]
        mags = torch.from_numpy(np.stack([
            frequency_remap_linear(image_to_linear(r["path"])[0], sr=ca.SR, n_fft_out=N_FFT)[BAND_LO:BAND_HI]
            for r in batch]).astype(np.float32))
        audio = reconstruct(model, mags)
        errors.append(spectral_error(audio, mags))
        for r, y in zip(batch, audio.cpu().numpy()):
            wav = OUT / "sonification_phase_soni_v3_audio" / r["split"] / r["cls"] / f"{r['stem']}.wav"
            wav.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(wav), y * (0.99 / max(np.abs(y).max(), 1e-9)), ca.SR)       # same loudness rule as before
            bands.append(ca.audio_features(sf.read(str(wav), dtype="float32")[0], "phase_soni_v3")[0])
        if done % 320 == 0:
            ca.log(f"part {part}: {done + len(batch)}/{len(index)} images")
    np.savez(part_file, index=index, bands=np.stack(bands), spectral_error=np.concatenate(errors))
    ca.log(f"part {part}: spectral error {np.concatenate(errors).mean():.4f}")


def load_features():
    rows = load_rows()
    bands, errors = np.full((len(rows), ca.BANDS, ca.FRAMES), np.nan, np.float32), np.full(len(rows), np.nan)
    for p in range(PARTS):
        with np.load(OUT / "features" / f"part{p}.npz") as d:
            bands[d["index"]], errors[d["index"]] = d["bands"], d["spectral_error"]
    assert np.isfinite(bands).all() and np.isfinite(errors).all()
    return bands, np.array([CLASSES.index(r["cls"]) for r in rows]), np.array([r["split"] == "train" for r in rows]), errors


def run(size, seed, epochs=ca.EPOCHS):
    part = RESULTS / "parts" / f"{size}_seed{seed}.npz"
    ca.must_be_new(part)
    part.parent.mkdir(parents=True, exist_ok=True); (OUT / "models").mkdir(exist_ok=True)
    bands, label, train, _ = load_features()
    order = np.random.default_rng(seed).permutation(np.where(train)[0])      # one order per seed, so small sets are inside large ones
    chosen = order if size == "all" else np.concatenate([order[label[order] == c][:int(size)] for c in range(len(CLASSES))])
    use = np.concatenate([np.sort(chosen), np.where(~train)[0]])
    is_train = np.arange(len(use)) < len(chosen)
    name = f"E006_{size}_seed{seed}"
    prob, _, model, (mean, std) = ca.model_b(bands[use], label[use], is_train, seed, False, name, epochs)
    right = prob.argmax(1) == label[use]
    torch.save(dict(model=model.state_dict(), mean=mean, std=std, classes=CLASSES), OUT / "models" / f"{name}.pt")
    np.savez(part, prob=prob[~is_train], label=label[use][~is_train], n_train=len(chosen), train_acc=right[is_train].mean())
    ca.log(f"{size} per class, seed {seed} | {len(chosen)} training clips {100 * right[is_train].mean():.1f}% | "
           f"{(~is_train).sum()} test clips {100 * right[~is_train].mean():.1f}%")


def report():
    ca.must_be_new(RESULTS / "RESULTS.md")
    _, all_label, train, errors = load_features()
    label = all_label[~train]
    boot = np.random.default_rng(42).integers(0, len(label), (10000, len(label)))

    def interval(x):
        lo, hi = np.percentile(100 * x[boot].mean(1), [2.5, 97.5])
        return 100 * x.mean(), lo, hi

    common = 100 * np.bincount(label).max() / len(label)
    lines = ["# E006 results: more data for the audio classifier (15 ball classes)", "",
             f"Plan: `experiments/E006_15class_audio.md`. {train.sum()} training and {len(label)} test images, 3 seeds. "
             "Brackets: 95% bootstrap interval over test images.", "",
             f"Guessing: {100 / len(CLASSES):.1f}% at random, {common:.1f}% by always naming the most common class. "
             f"PhaseNet (trained on vehicles) spectral error on these images: {errors.mean():.4f}.", "",
             "| Clips per class | Training clips | Test accuracy | By seed | Macro F1 | On training clips | Gap |", "|---" * 7 + "|"]
    right, guesses = {}, {}
    for size in SIZES:
        guess, seen = [], []
        for seed in SEEDS:
            with np.load(RESULTS / "parts" / f"{size}_seed{seed}.npz") as d:
                assert (d["label"] == label).all()
                guess.append(d["prob"].argmax(1)); seen.append(float(d["train_acc"])); n = int(d["n_train"])
        guesses[size] = guess
        right[size] = (np.stack(guess) == label).mean(0)
        a, lo, hi = interval(right[size])
        f1 = np.mean([f1_score(label, g, average="macro") for g in guess])
        lines.append(f"| {size} | {n} | {a:.1f}% ({lo:.1f} to {hi:.1f}) | " + ", ".join(f"{100 * (g == label).mean():.1f}" for g in guess)
                     + f" | {f1:.3f} | {100 * np.mean(seen):.1f}% | {100 * np.mean(seen) - a:.1f} |")
    lines += ["", "## Gain from more data (points, same test images)", "", "| Comparison | Difference |", "|---|---|"]
    for x, y in (("all", "79"), ("158", "79"), ("316", "158"), ("all", "316")):
        lines.append("| {} minus {} | {:+.1f} ({:+.1f} to {:+.1f}) |".format(x, y, *interval(right[x] - right[y])))
    cm = np.mean([confusion_matrix(label, g) for g in guesses["all"]], 0)
    f1 = np.mean([f1_score(label, g, average=None) for g in guesses["all"]], 0)
    lines += ["", "## By class, trained on all clips", "", "| Class | Test images | Recognised | F1 | Most often mistaken for |", "|---" * 5 + "|"]
    for c in np.argsort(-f1):
        wrong = cm[c].copy(); wrong[c] = 0
        lines.append(f"| {CLASSES[c]} | {cm[c].sum():.0f} | {100 * cm[c, c] / cm[c].sum():.0f}% | {f1[c]:.2f} | "
                     f"{CLASSES[wrong.argmax()]} ({100 * wrong.max() / cm[c].sum():.0f}%) |")
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    np.savetxt(RESULTS / "confusion_all.csv", cm, delimiter=",", fmt="%.1f", header=",".join(CLASSES), comments="")
    ca.log("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["list", "sonify", "run", "report"])
    ap.add_argument("--part", type=int, choices=range(PARTS))
    ap.add_argument("--size", choices=SIZES)
    ap.add_argument("--seed", type=int, choices=SEEDS)
    args = ap.parse_args()
    tag = {"sonify": f"_part{args.part}", "run": f"_{args.size}_seed{args.seed}"}.get(args.stage, "")
    if "None" in tag:
        ap.error("sonify needs --part; run needs --size and --seed")
    ca.log_file = ROOT / "logs" / f"E006_{args.stage}{tag}.log"
    t0 = time.time()
    if args.stage == "sonify":
        sonify(args.part)
    elif args.stage == "run":
        run(args.size, args.seed)
    else:
        {"list": list_images, "report": report}[args.stage]()
    ca.log(f"DONE in {time.time() - t0:.0f} s")
