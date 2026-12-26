"""phase_soni_v3: the same PhaseNet as phase_soni_v2, trained better. Plan: experiments/E003_better_phasenet.md

Three stages, run one at a time:
    python PhaseNet/phase_soni_v3.py diagnose   why does v2 fall behind Griffin-Lim? (no training)
    python PhaseNet/phase_soni_v3.py screen     try the training settings below on part of the data
    python PhaseNet/phase_soni_v3.py final      train the winner on all 5 folds and convert the dataset

unet.py and phase_soni_v2 are only read, never changed.
"""
import argparse, csv, json, os, shutil, sys, time
os.environ["KMP_DUPLICATE_LIB_OK"] = "True"
from pathlib import Path
import cv2, librosa
import numpy as np
import soundfile as sf
import torch
from torch.utils.tensorboard import SummaryWriter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT)]
from unet import (PhaseNet, phase_from_model, istft_band, stft_mag, band_to_full, spectral_convergence,
                  SR, N_FFT, HOP, WIN, N_BINS, BAND_LO, BAND_HI, AUDIO_LEN)
from sonification.sonification_v6 import frequency_remap_linear
from sonification.controller import save_spectrogram

BATCH, LR, SEED, FOLDS = 8, 3e-4, 42, 5          # same as phase_soni_v2
SETTINGS = {
    #  name              epochs  band_loss  mirror
    "v2_training":       (30,    False,     False),   # reference: exactly how phase_soni_v2 was trained
    "longer":            (150,   False,     False),
    "longer_band":       (150,   True,      False),
    "longer_band_mirror": (150,  True,      True),
}
VAL_FOLD = 1                                     # screening validates on fold 1 and never touches fold 0

E001, E002 = ROOT / "data" / "E001_4Class", ROOT / "data" / "E002_PhaseNet"
OUT = ROOT / "data" / "E003_PhaseNet"
RESULTS = ROOT / "experiments" / "E003" / "results"
RUNS = ROOT / "runs"
V2_MODELS, V3_MODELS = HERE / "phase_soni_v2_models", HERE / "phase_soni_v3_models"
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


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf8")


# ---- data: same steps as phase_soni_v2 ----
def image_to_linear(path):
    """v6 / I-GLA preprocessing: 513 x 128 linear magnitude, plus the plain image (0..1, flipped)."""
    image = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (128, 513))
    image = np.flipud(image.astype(np.float32) / 255.0)
    return librosa.db_to_amplitude(librosa.amplitude_to_db(image + 1e-7, ref=np.max)), image


def load_data():
    with open(E001 / "manifest.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    mags = torch.from_numpy(np.stack([
        frequency_remap_linear(image_to_linear(r["path"])[0], sr=SR, n_fft_out=N_FFT)[BAND_LO:BAND_HI]
        for r in rows]).astype(np.float32))
    return rows, np.array([int(r["fold"]) for r in rows]), mags


# ---- training ----
def loss_parts(model, mag_band):
    """phase_soni_v2's loss, split in three: spectral error, log difference inside 1-4 kHz, and outside it.
    Their sum is exactly the v2 loss."""
    audio = istft_band(mag_band, phase_from_model(model, mag_band))
    S, S_hat = band_to_full(mag_band), stft_mag(audio)
    sc = (torch.linalg.norm((S - S_hat).flatten(1), dim=1) / torch.linalg.norm(S.flatten(1), dim=1)).mean()
    diff = (torch.log(S_hat + 1e-5) - torch.log(S + 1e-5)).abs().mean(dim=(0, 2))      # one value per frequency row
    inside = diff[BAND_LO:BAND_HI].sum() / N_BINS
    outside = (diff[:BAND_LO].sum() + diff[BAND_HI:].sum()) / N_BINS
    return sc, inside, outside


@torch.no_grad()
def reconstruct(model, m):
    model.eval()
    return torch.cat([istft_band(b, phase_from_model(model, b)) for b in m.to(dev).split(BATCH)])


@torch.no_grad()
def spectral_error(audio, m):
    """One value per image, over the full spectrum: leaks outside 1-4 kHz count."""
    return torch.cat([spectral_convergence(a, b.to(dev)) for a, b in zip(audio.split(BATCH), m.split(BATCH))]).cpu().numpy()


def train(setting, train_m, held_m, name):
    epochs, band_loss, mirror = SETTINGS[setting]
    torch.manual_seed(SEED)
    model = PhaseNet().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    t0 = time.time()
    with SummaryWriter(RUNS / name) as tb:
        for epoch in range(1, epochs + 1):
            model.train()
            losses = []
            for idx in torch.randperm(len(train_m)).split(BATCH):
                m = train_m[idx]
                if mirror:                                        # left-right mirrored image = time reversed
                    flip = torch.rand(len(m)) < 0.5
                    m[flip] = m[flip].flip(-1)                    # train_m[idx] is a copy, the data is not changed
                sc, inside, outside = loss_parts(model, m.to(dev))
                loss = sc + inside if band_loss else sc + inside + outside
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
            sched.step()
            if epoch % 5 == 0 or epoch == 1:
                err = spectral_error(reconstruct(model, held_m), held_m).mean()
                tb.add_scalar("train_loss", np.mean(losses), epoch)
                tb.add_scalar("held_out_spectral_error", err, epoch)
                log(f"{name} | epoch {epoch}/{epochs} | train loss {np.mean(losses):.4f} | "
                    f"held-out spectral error {err:.4f} | {time.time() - t0:.0f} s")
    return model


# ---- stage 1 ----
@torch.no_grad()
def griffin_lim_curve(m, marks, momentum=0.99):
    """Same algorithm as librosa.griffinlim (copied from phase_soni_v1). Spectral error after each mark."""
    S = band_to_full(m).to(torch.complex64)
    win = torch.hann_window(WIN, device=S.device)
    g = torch.Generator(device=S.device).manual_seed(0)
    angles = torch.polar(torch.ones_like(S.real), 2 * np.pi * torch.rand(S.shape, generator=g, device=S.device))
    rebuilt, out = torch.zeros_like(S), {}
    to_audio = lambda a: torch.istft(S * a, N_FFT, HOP, WIN, win, center=True, length=AUDIO_LEN)
    for i in range(1, max(marks) + 1):
        previous = rebuilt
        rebuilt = torch.stft(to_audio(angles), N_FFT, HOP, WIN, win, center=True, pad_mode="constant", return_complex=True)
        angles = rebuilt - (momentum / (1 + momentum)) * previous
        angles = angles / (angles.abs() + 1e-16)
        if i in marks:
            out[i] = spectral_convergence(to_audio(angles), m).cpu().numpy()
    return out


def diagnose():
    must_be_new(RESULTS / "diagnose.json")
    rows, fold, mags = load_data()
    seen, unseen, parts = [], [], []
    for k in range(FOLDS):
        model = PhaseNet().to(dev)
        model.load_state_dict(torch.load(V2_MODELS / f"fold{k}.pt", map_location=dev, weights_only=True))
        for m, box in ((mags[fold != k], seen), (mags[fold == k], unseen)):
            box.append(spectral_error(reconstruct(model, m), m).mean())
        with torch.no_grad():
            parts += [[p.item() for p in loss_parts(model, b.to(dev))] for b in mags[fold != k].split(BATCH)]
        log(f"v2 fold {k}: spectral error on its training images {seen[-1]:.4f}, on new images {unseen[-1]:.4f}")
    sc, inside, outside = np.mean(parts, axis=0)
    log(f"v2 mean: training images {np.mean(seen):.4f}, new images {np.mean(unseen):.4f}")
    log(f"v2 loss parts: spectral error {sc:.4f}, log inside 1-4 kHz {inside:.4f}, log outside {outside:.4f}")

    marks = (1, 2, 4, 8, 16, 32, 64, 128, 256, 500)
    curves = [griffin_lim_curve(b.to(dev), marks) for b in mags.split(BATCH)]
    curve = {n: float(np.concatenate([c[n] for c in curves]).mean()) for n in marks}
    log("Griffin-Lim spectral error by iterations: " + ", ".join(f"{n}: {e:.4f}" for n, e in curve.items()))
    save_json(dict(v2_training_images=[float(x) for x in seen], v2_new_images=[float(x) for x in unseen],
                   v2_loss_parts=dict(spectral_error=sc, log_inside=inside, log_outside=outside),
                   griffin_lim=curve), RESULTS / "diagnose.json")


# ---- stage 2 ----
def screen():
    must_be_new(RESULTS / "screen.json")
    rows, fold, mags = load_data()
    train_m, val_m = mags[(fold != 0) & (fold != VAL_FOLD)], mags[fold == VAL_FOLD]
    log(f"screening: {len(train_m)} training images, {len(val_m)} validation images (fold {VAL_FOLD}), fold 0 unused")
    results = {}
    for setting in SETTINGS:
        model = train(setting, train_m, val_m, f"E003_screen_{setting}")
        results[setting] = dict(training=float(spectral_error(reconstruct(model, train_m), train_m).mean()),
                                validation=float(spectral_error(reconstruct(model, val_m), val_m).mean()))
        log(f"##### {setting}: training {results[setting]['training']:.4f}, validation {results[setting]['validation']:.4f}")
    winner = min(results, key=lambda s: results[s]["validation"])      # final epoch, not the best epoch
    log(f"winner: {winner}")
    save_json(dict(winner=winner, results=results), RESULTS / "screen.json")


# ---- stage 3 ----
def measure(wav, path):
    """Copied from phase_soni_v2: spectral error and image correlation, taken from the saved audio."""
    lin, image = image_to_linear(path)
    S = frequency_remap_linear(lin, sr=SR, n_fft_out=N_FFT)
    y, _ = sf.read(str(wav), dtype="float32")
    S_hat = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    S_hat = S_hat * (S * S_hat).sum() / (S_hat ** 2).sum()           # undo the loudness change
    row_hz = 1000 + 3000 * np.linspace(0, 1, 513)                    # where each image row was placed
    hz = np.linspace(0, SR / 2, N_BINS)
    recovered = np.stack([np.interp(row_hz, hz, c) for c in S_hat.T], 1)
    return np.linalg.norm(S - S_hat) / np.linalg.norm(S), np.corrcoef(recovered.ravel(), image.ravel())[0, 1]


def final():
    must_be_new(OUT, V3_MODELS, RESULTS / "reconstruction.csv")
    if not (RESULTS / "screen.json").exists():
        sys.exit("Run the screen stage first.")
    setting = json.loads((RESULTS / "screen.json").read_text(encoding="utf8"))["winner"]
    if setting == "v2_training":
        sys.exit("No setting beat v2's training, so there is nothing new to train.")
    rows, fold, mags = load_data()
    OUT.mkdir(parents=True); V3_MODELS.mkdir()
    shutil.copy(E001 / "manifest.csv", OUT / "manifest.csv")
    log(f"final: training '{setting}' on all {FOLDS} folds")

    audio = torch.zeros(len(rows), AUDIO_LEN)      # every image by the network that did not see it
    for k in range(FOLDS):
        model = train(setting, mags[fold != k], mags[fold == k], f"E003_final_fold{k}")
        torch.save(model.state_dict(), V3_MODELS / f"fold{k}.pt")
        audio[np.where(fold == k)[0]] = reconstruct(model, mags[fold == k]).cpu()

    quality = []
    for r, y in zip(rows, audio.numpy()):
        wav = OUT / "sonification_phase_soni_v3_audio" / r["cls"] / f"{r['stem']}.wav"
        png = OUT / "sonification_phase_soni_v3_spectrogram" / r["cls"] / f"{r['stem']}.png"
        wav.parent.mkdir(parents=True, exist_ok=True); png.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(wav), y * (0.99 / max(np.abs(y).max(), 1e-9)), SR)      # same loudness rule as v6
        save_spectrogram(wav, png, N_FFT, (1000, 4000))                      # same picture as E001
        e, c = measure(wav, r["path"])
        quality.append(dict(version="phase_soni_v3", image=f"{r['cls']}/{r['stem']}", spectral_error=e, image_correlation=c))
    with open(RESULTS / "reconstruction.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(quality[0])); w.writeheader(); w.writerows(quality)

    # Compare with v6 and v2 on the same images; their values were measured the same way in E002.
    old = {}
    with open(ROOT / "experiments" / "E002" / "results" / "reconstruction.csv", newline="") as f:
        for q in csv.DictReader(f):
            old[q["version"], q["image"]] = q
    boot = np.random.default_rng(SEED).integers(0, len(rows), (10000, len(rows)))
    for m in ("spectral_error", "image_correlation"):
        new = np.array([q[m] for q in quality])
        log(f"{m}: phase_soni_v3 {new.mean():.4f}")
        for v in ("v6", "phase_soni_v2"):
            before = np.array([float(old[v, q["image"]][m]) for q in quality])
            lo, hi = np.percentile((new - before)[boot].mean(1), [2.5, 97.5])
            log(f"    {v} {before.mean():.4f}, difference {(new - before).mean():+.4f} (95% interval {lo:+.4f} to {hi:+.4f})")


if __name__ == "__main__":
    stages = {"diagnose": diagnose, "screen": screen, "final": final}
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=list(stages))
    stage = ap.parse_args().stage
    log_file = ROOT / "logs" / f"E003_{stage}.log"
    log_file.parent.mkdir(exist_ok=True)
    stages[stage]()
    log("DONE")
