"""E007 follow-up: at 256 pitches, is it PhaseNet or the 1-4 kHz step that loses detail?
Plan: "Added after the first run" in experiments/E007_stronger_gru.md

    python experiments/E007/find_cause.py features                          v6 at 64 and 256 pitches, and the detail kept by each sound
    python experiments/E007/find_cause.py run --input v6 --pitches 256 --seeds a
    python experiments/E007/find_cause.py report

v6 = 1-4 kHz with Griffin-Lim, phase_soni_v3 = 1-4 kHz with PhaseNet, IGLA = full range with Griffin-Lim.
Small GRU of E005. Training comes from E005 and stronger_gru.py, which are not changed.
"""
import argparse, time
import stronger_gru as sg                        # first: it sets the thread limits and paths
import classify_audio as ca
import numpy as np
import soundfile as sf

ROOT = sg.ROOT
OUT, RESULTS = ROOT / "data" / "E007_v6", ROOT / "experiments" / "E007" / "results_find_cause"
SEEDS = {"a": (42, 43, 44), "b": (45, 46, 47), "c": (48, 49, 50, 51)}       # a was already run in E007, except for v6
INPUTS = ("original_image", "IGLA", "v6", "phase_soni_v3")
ca.VERSIONS["v6"] = ca.VERSIONS["phase_soni_v3"]                            # same frame size and range
e007_load = sg.load_features


def load_features(version, k):
    if version != "v6":
        return e007_load(version, k)
    with np.load(OUT / "features.npz") as d:
        return d[f"bands_{ca.BANDS}"], d["clip"]


def features():
    ca.must_be_new(OUT, RESULTS / "detail.md")
    rows, fold, _ = ca.load_rows()
    audio = [sf.read(str(ca.E001 / "sonification_v6_audio" / r["cls"] / f"{r['stem']}.wav"), dtype="float32")[0] for r in rows]
    made = {}
    for n in (64, 256):
        ca.BANDS = n
        made[n] = [ca.audio_features(y, "v6") for y in audio]
    OUT.mkdir(parents=True)
    np.savez(OUT / "features.npz", clip=np.stack([c for _, c in made[256]]),
             **{f"bands_{n}": np.stack([b for b, _ in m]) for n, m in made.items()})

    ca.BANDS = 256
    image = load_features("original_image", 0)[0]
    fine = lambda b: b - np.repeat(b.reshape(len(b), 64, 4, 128).mean(2), 4, 1)     # what 64 pitches cannot show
    match = lambda a, b: np.array([np.corrcoef(x.ravel(), y.ravel())[0, 1] for x, y in zip(a, b)])
    own = np.stack([load_features("phase_soni_v3", k)[0] for k in range(ca.FOLDS)])
    each = np.arange(len(rows))
    sounds = {"IGLA": load_features("IGLA", 0)[0], "v6": load_features("v6", 0)[0],
              "phase_soni_v3, test clips": own[fold, each],                         # network that never saw the image
              "phase_soni_v3, training clips": own[(fold + 1) % ca.FOLDS, each]}    # network that trained on it
    lines = ["# Detail kept by each sound at 256 pitches, no classifier", "",
             "Compared with the original image, mean over 395 images. Fine detail: what is left after taking away the "
             "64-pitch view. Error: typical difference in dB after matching the loudness.", "",
             "| Sound | Match, all | Match, fine detail only | Error (dB) |", "|---|---|---|---|"]
    for name, b in sounds.items():
        d = b - image
        rms = np.sqrt(((d - d.mean((1, 2), keepdims=True)) ** 2).mean((1, 2)))
        lines.append(f"| {name} | {np.nanmean(match(b, image)):.4f} | {np.nanmean(match(fine(b), fine(image))):.4f} | {rms.mean():.2f} |")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "detail.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    ca.log("\n".join(lines))


def run(version, pitches, group):
    ca.BANDS, ca.AudioGRU, ca.augment, ca.load_features = pitches, sg.SmallGRU, sg.augment, load_features
    ca.SEEDS, ca.RESULTS, ca.OUT, ca.RUNS = SEEDS[group], RESULTS, OUT, ROOT / "runs" / "E007_find_cause"
    ca.run(version, f"small_{pitches}_{group}")


def report():
    ca.must_be_new(RESULTS / "RESULTS.md")
    _, _, label = ca.load_rows()

    def load(file):
        with np.load(file) as d:
            assert (d["label"] == label).all()
            return d["prob"].argmax(2) == label

    right = {}
    for v in INPUTS:
        first = RESULTS if v == "v6" else sg.RESULTS
        files = [first / "parts" / (f"{v}__small_256_a.npz" if v == "v6" else f"{v}__small_256.npz")]
        files += [RESULTS / "parts" / f"{v}__small_256_{g}.npz" for g in "bc"]
        right[v] = np.concatenate([load(f) for f in files])
        assert len(right[v]) == 10
    boot = np.random.default_rng(42).integers(0, len(label), (10000, len(label)))

    def interval(x):
        lo, hi = np.percentile(100 * x[boot].mean(1), [2.5, 97.5])
        return 100 * x.mean(), lo, hi

    lines = ["# E007 follow-up: PhaseNet or the 1-4 kHz step?", "",
             "Plan: `experiments/E007_stronger_gru.md`. 256 pitches, small GRU, 395 images, 5 folds, 10 seeds. "
             "Brackets: 95% bootstrap interval over images.", "",
             "| Input | Range | Phase | Accuracy | Spread over seeds |", "|---" * 5 + "|"]
    kind = {"original_image": ("-", "no sound"), "IGLA": ("0-11 kHz", "Griffin-Lim"), "v6": ("1-4 kHz", "Griffin-Lim"),
            "phase_soni_v3": ("1-4 kHz", "PhaseNet")}
    for v in INPUTS:
        by_seed = 100 * right[v].mean(1)
        lines.append(f"| {v} | {kind[v][0]} | {kind[v][1]} | " + "{:.1f}% ({:.1f} to {:.1f})".format(*interval(right[v].mean(0)))
                     + f" | {by_seed.min():.1f} to {by_seed.max():.1f} |")
    lines += ["", "| Comparison | What it isolates | All 10 seeds | Only the 7 new seeds |", "|---|---|---|---|"]
    new = lambda v: right[v][3:]
    result = {}
    for a, b, what in (("v6", "IGLA", "the 1-4 kHz step"), ("phase_soni_v3", "v6", "PhaseNet"), ("v6", "original_image", "1-4 kHz sound"),
                       ("phase_soni_v3", "original_image", "the whole method"), ("IGLA", "original_image", "IGLA sound"),
                       ("phase_soni_v3", "IGLA", "both changes")):
        result[a, b] = interval(right[a].mean(0) - right[b].mean(0))
        lines.append(f"| {a} minus {b} | {what} | " + "{:+.1f} ({:+.1f} to {:+.1f}) | ".format(*result[a, b])
                     + "{:+.1f} ({:+.1f} to {:+.1f}) |".format(*interval(new(a).mean(0) - new(b).mean(0))))
    with np.load(sg.E005_RESULTS / "parts" / "phase_soni_v3__B.npz") as d:
        v3_64 = d["prob"].argmax(2) == label
    v6_64 = load(RESULTS / "parts" / "v6__small_64_a.npz")
    lines += ["", "At 64 pitches (3 seeds): v6 {:.1f}%, phase_soni_v3 {:.1f}%, difference ".format(100 * v6_64.mean(), 100 * v3_64.mean())
              + "{:+.1f} ({:+.1f} to {:+.1f}).".format(*interval(v3_64.mean(0) - v6_64.mean(0)))]
    phasenet, step = result["phase_soni_v3", "v6"][2] < 0, result["v6", "original_image"][2] < 0
    lines += ["", "By the rule in the plan: **" + {(True, True): "both", (True, False): "PhaseNet", (False, True): "the 1-4 kHz step",
                                                  (False, False): "undecided"}[phasenet, step] + "**"]
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    ca.log("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["features", "run", "report"])
    ap.add_argument("--input", choices=INPUTS)
    ap.add_argument("--pitches", type=int, choices=(64, 256))
    ap.add_argument("--seeds", choices=list(SEEDS))
    args = ap.parse_args()
    if args.stage == "run" and not (args.input and args.pitches and args.seeds):
        ap.error("run needs --input, --pitches and --seeds")
    tag = f"_{args.input}_{args.pitches}_{args.seeds}" if args.stage == "run" else ""
    ca.log_file = ROOT / "logs" / f"E007_find_cause_{args.stage}{tag}.log"
    t0 = time.time()
    if args.stage == "run":
        run(args.input, args.pitches, args.seeds)
    else:
        {"features": features, "report": report}[args.stage]()
    ca.log(f"DONE in {time.time() - t0:.0f} s")
