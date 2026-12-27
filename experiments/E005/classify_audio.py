"""E005: recognise the class from the sonified audio itself. Plan: experiments/E005_audio_classification.md

    python experiments/E005/classify_audio.py features   audio -> features, saved once
    python experiments/E005/classify_audio.py check      short test run, saves nothing
    python experiments/E005/classify_audio.py run --version IGLA --model B
                                                         one part: all folds and seeds of one version and model.
                                                         The 6 parts are independent and can run at the same time.
    python experiments/E005/classify_audio.py report     joins the 6 parts into RESULTS.md
"""
import argparse, csv, io, os, sys, time
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "2")                # several parts share the processor
from pathlib import Path
import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "PhaseNet"), str(ROOT)]

SR, FOLDS, FRAMES, BANDS = 22050, 5, 128, 64
#  version          n_fft  frequency range the image occupies (Hz)
VERSIONS = {"IGLA": (1024, (0, 11025)), "phase_soni_v3": (4096, (1000, 4000))}
MODELS = ("A", "B", "B_shuffled")
CLASSES = ["Bus", "Car", "Truck", "motorcycle"]
SEEDS, EPOCHS, BATCH, LR, WEIGHT_DECAY = (42, 43, 44), 80, 32, 1e-3, 1e-2
MARGIN = -5.0                                    # points; "as well as IGLA", fixed before the run

E001, E003 = ROOT / "data" / "E001_4Class", ROOT / "data" / "E003_PhaseNet"
OUT = ROOT / "data" / "E005_AudioClassification"
RESULTS = ROOT / "experiments" / "E005" / "results"
RUNS = ROOT / "runs"
dev = torch.device("cuda")
log_file = None


def log(text):
    print(text, flush=True)
    with open(log_file, "a", encoding="utf8") as f:
        f.write(text + "\n")


def must_be_new(*paths):
    for p in paths:
        if p.exists():
            sys.exit(f"{p} already exists; nothing is overwritten.")


def load_rows():
    with open(E001 / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows, np.array([int(r["fold"]) for r in rows]), np.array([CLASSES.index(r["cls"]) for r in rows])


# ---- audio -> features ----
def audio_features(y, version):
    """bands: 64 log energies x 128 frames. clip: loudness, centroid, bandwidth, flatness (mean and spread)."""
    n_fft, (lo, hi) = VERSIONS[version]
    power = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=n_fft // 2)) ** 2
    hz = librosa.fft_frequencies(sr=SR, n_fft=n_fft)
    keep = (hz >= lo) & (hz <= hi)
    power, hz = power[keep], hz[keep]
    band = np.minimum(((hz - lo) / (hi - lo) * BANDS).astype(int), BANDS - 1)
    energy = np.stack([power[band == b].mean(0) for b in range(BANDS)])
    db = 10 * np.log10(np.maximum(energy, energy.max() * 1e-8))          # floor: 80 dB below the loudest

    p = power + power.max() * 1e-8
    share = p / p.sum(0)
    centroid = (share * hz[:, None]).sum(0)
    bandwidth = np.sqrt((share * (hz[:, None] - centroid) ** 2).sum(0))
    flatness = np.exp(np.log(p).mean(0)) / p.mean(0)
    loudness = 10 * np.log10(p.mean(0))
    per_frame = np.stack([loudness, centroid, bandwidth, flatness])
    assert db.shape == (BANDS, FRAMES) and np.isfinite(db).all() and np.isfinite(per_frame).all()
    return db.astype(np.float32), np.concatenate([per_frame.mean(1), per_frame.std(1)]).astype(np.float32)


def through_wav(y):
    """The same loudness rule and 16-bit WAV step as every saved clip, in memory."""
    box = io.BytesIO()
    sf.write(box, y * (0.99 / max(np.abs(y).max(), 1e-9)), SR, format="WAV", subtype="PCM_16")
    box.seek(0)
    return sf.read(box, dtype="float32")[0]


def features():
    from phase_soni_v3 import load_data, reconstruct
    from unet import PhaseNet
    must_be_new(OUT)
    rows, fold, label = load_rows()
    wavs = [E001 / "sonification_IGLA_audio" / r["cls"] / f"{r['stem']}.wav" for r in rows]
    igla = [audio_features(sf.read(str(w), dtype="float32")[0], "IGLA") for w in wavs]
    log(f"IGLA: {len(igla)} clips")

    rows2, _, mags = load_data()
    assert [r["path"] for r in rows2] == [r["path"] for r in rows]
    per_fold = []
    for k in range(FOLDS):                       # network k has never seen fold k; it converts every clip
        model = PhaseNet().to(dev)
        model.load_state_dict(torch.load(ROOT / "PhaseNet" / "phase_soni_v3_models" / f"fold{k}.pt",
                                         map_location=dev, weights_only=True))
        audio = reconstruct(model, mags).cpu().numpy()
        per_fold.append([audio_features(through_wav(y), "phase_soni_v3") for y in audio])
        gap = []                                 # its test clips must equal the ones saved in E003
        for i in np.where(fold == k)[0]:
            w = E003 / "sonification_phase_soni_v3_audio" / rows[i]["cls"] / f"{rows[i]['stem']}.wav"
            gap.append(np.abs(sf.read(str(w), dtype="float32")[0] - through_wav(audio[i])).max())
        log(f"phase_soni_v3 network {k}: {len(audio)} clips, largest difference from the E003 clips {max(gap):.5f}")
    OUT.mkdir(parents=True)
    np.savez(OUT / "features.npz",
             IGLA_bands=np.stack([b for b, _ in igla]), IGLA_clip=np.stack([c for _, c in igla]),
             phase_soni_v3_bands=np.stack([[b for b, _ in f] for f in per_fold]),
             phase_soni_v3_clip=np.stack([[c for _, c in f] for f in per_fold]))


def load_features(version, k):
    with np.load(OUT / "features.npz") as d:
        bands, clip = d[f"{version}_bands"], d[f"{version}_clip"]
    return (bands[k], clip[k]) if version == "phase_soni_v3" else (bands, clip)


# ---- model A ----
def model_a(bands, clip, label, train):
    x = np.concatenate([bands.mean(2), bands.std(2), clip], 1)
    model = make_pipeline(StandardScaler(),
                          LogisticRegressionCV(Cs=np.logspace(-4, 1, 11), cv=5, max_iter=5000))
    return model.fit(x[train], label[train]).predict_proba(x)


# ---- model B ----
class AudioGRU(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2 * BANDS, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(0.3),
            nn.Conv1d(width, width, 5, padding=2), nn.BatchNorm1d(width), nn.ReLU(), nn.Dropout(0.3))
        self.gru = nn.GRU(width, width, batch_first=True, bidirectional=True)
        self.score = nn.Linear(2 * width, 1)
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(2 * width, len(CLASSES)))

    def forward(self, bands):
        change = torch.diff(bands, dim=2, prepend=bands[:, :, :1])       # after any shuffling, so no order is left in it
        h, _ = self.gru(self.conv(torch.cat([bands, change], 1)).transpose(1, 2))
        weight = self.score(h).softmax(1)                                # which frames count most
        return self.head((weight * h).sum(1)), weight.squeeze(2)


def shuffle_frames(x):
    order = torch.rand(len(x), 1, x.shape[2], device=x.device).argsort(2)
    return x.gather(2, order.expand_as(x))


def augment(x):
    """Training clips only. x is already scaled, so 0 is the average."""
    n = len(x)
    draw = lambda lo, hi: torch.randint(lo, hi, (n, 1), device=x.device)
    band, frame = torch.arange(BANDS, device=x.device)[None], torch.arange(FRAMES, device=x.device)[None]
    x = torch.where(torch.rand(n, 1, 1, device=x.device) < 0.5, x.flip(2), x)
    x = x.gather(1, (band - draw(-2, 3)).clamp(0, BANDS - 1)[:, :, None].expand_as(x))
    t, w, b, h = draw(0, FRAMES - 12), draw(0, 13), draw(0, BANDS - 8), draw(0, 9)
    hide = ((frame >= t) & (frame < t + w))[:, None, :] | ((band >= b) & (band < b + h))[:, :, None]
    return x.masked_fill(hide, 0)


def model_b(bands, label, train, seed, shuffled, name, epochs=EPOCHS):
    """Returns the class probabilities and attention for every clip, after the final epoch."""
    torch.manual_seed(seed)
    mean, std = bands[train].mean((0, 2))[:, None], bands[train].std((0, 2))[:, None] + 1e-6
    x = torch.from_numpy((bands - mean) / std).to(dev)
    y = torch.from_numpy(label).long().to(dev)
    x_eval = shuffle_frames(x) if shuffled else x
    train_i = torch.from_numpy(np.where(train)[0]).to(dev)
    test_i = torch.from_numpy(np.where(~train)[0]).to(dev)
    model = AudioGRU().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    @torch.no_grad()
    def predict():
        model.eval()
        out = [model(b) for b in x_eval.split(128)]
        return torch.cat([o[0] for o in out]).softmax(1), torch.cat([o[1] for o in out])

    tb = SummaryWriter(RUNS / name) if name else None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for idx in train_i[torch.randperm(len(train_i), device=dev)].split(BATCH):
            b = augment(x[idx])
            loss = nn.functional.cross_entropy(model(shuffle_frames(b) if shuffled else b)[0], y[idx])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        sched.step()
        if tb and (epoch % 10 == 0 or epoch == 1):                       # only watched, never used to choose anything
            right = predict()[0].argmax(1) == y
            tb.add_scalar("train_loss", total / len(train_i), epoch)
            tb.add_scalar("train_accuracy", right[train_i].float().mean(), epoch)
            tb.add_scalar("test_accuracy", right[test_i].float().mean(), epoch)
    if tb:
        tb.close()
    prob, attention = predict()
    return prob.cpu().numpy(), attention.cpu().numpy(), model, (mean, std)


# ---- runs ----
def check():
    rows, fold, label = load_rows()
    log(f"model B has {sum(p.numel() for p in AudioGRU().parameters())} parameters")
    for version in VERSIONS:
        bands, clip = load_features(version, 0)
        train = fold != 0
        t0 = time.time()
        assert model_a(bands, clip, label, train).shape == (len(rows), 4)
        t1 = time.time()
        for shuffled in (False, True):
            prob, attention, _, _ = model_b(bands, label, train, 42, shuffled, None, epochs=3)
            assert prob.shape == (len(rows), 4) and attention.shape == (len(rows), FRAMES) and np.isfinite(prob).all()
        log(f"{version}: ok, model A {t1 - t0:.1f} s, model B {(time.time() - t1) / 6:.2f} s per epoch")


def run(version, name):
    part = RESULTS / "parts" / f"{version}__{name}.npz"
    must_be_new(part)
    rows, fold, label = load_rows()
    n = len(rows)
    part.parent.mkdir(parents=True, exist_ok=True); (OUT / "models").mkdir(exist_ok=True)
    seeds = (0,) if name == "A" else SEEDS                               # A gives the same answer every time
    p, att, seen = np.zeros((len(seeds), n, 4)), np.zeros((len(seeds), n, FRAMES)), []
    for k in range(FOLDS):
        train = fold != k
        bands, clip = load_features(version, k)
        for s, seed in enumerate(seeds):
            if name == "A":
                prob = model_a(bands, clip, label, train)
            else:
                run_name = f"E005_{version}_{name}_fold{k}_seed{seed}"
                prob, a, model, (mean, std) = model_b(bands, label, train, seed, name == "B_shuffled", run_name)
                att[s, ~train] = a[~train]
                if name == "B":
                    torch.save(dict(model=model.state_dict(), mean=mean, std=std), OUT / "models" / f"{run_name}.pt")
            p[s, ~train] = prob[~train]
            right = prob.argmax(1) == label
            seen.append(right[train].mean())
            log(f"{version} | {name} | fold {k} seed {seed} | training clips {100 * right[train].mean():.1f}% | "
                f"test clips {100 * right[~train].mean():.1f}%")
    np.savez(part, prob=p, attention=att, train_acc=np.mean(seen), label=label, fold=fold,
             image=np.array([f"{r['cls']}/{r['stem']}" for r in rows]))


def join():
    must_be_new(RESULTS / "RESULTS.md")
    _, _, label = load_rows()
    test_prob, train_acc = {}, {}
    for v in VERSIONS:
        for m in MODELS:
            with np.load(RESULTS / "parts" / f"{v}__{m}.npz") as d:
                assert (d["label"] == label).all() and np.allclose(d["prob"].sum(2), 1, atol=1e-4)
                test_prob[v, m], train_acc[v, m] = d["prob"], float(d["train_acc"])
    report(test_prob, train_acc, label)


def report(test_prob, train_acc, label):
    right = {key: (p.argmax(2) == label).mean(0) for key, p in test_prob.items()}     # per image, averaged over seeds
    boot = np.random.default_rng(42).integers(0, len(label), (10000, len(label)))

    def interval(x):
        lo, hi = np.percentile(100 * x[boot].mean(1), [2.5, 97.5])
        return 100 * x.mean(), lo, hi

    lines = ["# E005 results: class recognised from the audio", "",
             "Plan: `experiments/E005_audio_classification.md`. 395 images, 5 folds; model B averaged over 3 seeds. "
             "Brackets: 95% bootstrap interval over images.", "",
             "| Version | Model | Accuracy | By seed | Macro F1 | " + " | ".join(f"F1 {c}" for c in CLASSES) + " | On training clips |",
             "|---" * 10 + "|"]
    for (v, m), p in test_prob.items():
        guess = p.argmax(2)
        f1 = np.mean([f1_score(label, g, average=None) for g in guess], 0)
        a, lo, hi = interval(right[v, m])
        lines.append(f"| {v} | {m} | {a:.1f}% ({lo:.1f} to {hi:.1f}) | " + ", ".join(f"{100 * (g == label).mean():.1f}" for g in guess)
                     + f" | {f1.mean():.3f} | " + " | ".join(f"{x:.3f}" for x in f1) + f" | {100 * train_acc[v, m]:.1f}% |")
    lines += ["", "## Differences on the same images (points)", "", "| Comparison | Difference |", "|---|---|"]
    pairs = [(("phase_soni_v3", m), ("IGLA", m)) for m in ("A", "B", "B_shuffled")]
    pairs += [((v, "B"), (v, other)) for v in VERSIONS for other in ("A", "B_shuffled")]
    for x, y in pairs:
        d, lo, hi = interval(right[x] - right[y])
        lines.append(f"| {' '.join(x)} minus {' '.join(y)} | {d:+.1f} ({lo:+.1f} to {hi:+.1f}) |")
    _, lo, hi = interval(right["phase_soni_v3", "B"] - right["IGLA", "B"])
    verdict = "met" if lo > MARGIN else "not met: worse" if hi < MARGIN else "undecided"
    lines += ["", f"\"As well as IGLA\" (interval above {MARGIN:.0f} points, model B): **{verdict}**", ""]
    for v in VERSIONS:
        cm = np.mean([confusion_matrix(label, g) for g in test_prob[v, "B"].argmax(2)], 0)
        lines += [f"## Confusion, {v}, model B (clips, averaged over seeds)", "",
                  "| True class | " + " | ".join(f"said {c}" for c in CLASSES) + " |", "|---" * 5 + "|"]
        lines += [f"| {c} | " + " | ".join(f"{x:.1f}" for x in row) + " |" for c, row in zip(CLASSES, cm)] + [""]
    (RESULTS / "RESULTS.md").write_text("\n".join(lines), encoding="utf8")
    log("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["features", "check", "run", "report"])
    ap.add_argument("--version", choices=list(VERSIONS))
    ap.add_argument("--model", choices=MODELS)
    args = ap.parse_args()
    if args.stage == "run" and not (args.version and args.model):
        ap.error("run needs --version and --model")
    part = f"_{args.version}_{args.model}" if args.stage == "run" else ""
    log_file = ROOT / "logs" / f"E005_{args.stage}{part}.log"
    log_file.parent.mkdir(exist_ok=True)
    t0 = time.time()
    if args.stage == "run":
        run(args.version, args.model)
    else:
        {"features": features, "check": check, "report": join}[args.stage]()
    log(f"DONE in {time.time() - t0:.0f} s")
