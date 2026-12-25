"""Controller: runs the sonification versions over a dataset.

    python sonification/controller.py --output data/<new folder>
    python sonification/controller.py --versions v6 --output data/<new folder>

Each method lives in its own file. To add v7: write sonification_v7.py, then add one line below.
Output: <output>/sonification_<version>_audio/<class>/*.wav
        <output>/sonification_<version>_spectrogram/<class>/*.png   (224 x 224, for ResNet)
        <output>/manifest.csv   the images used and the test fold of each
"""
import argparse, csv, hashlib, os, sys, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, librosa, matplotlib, numpy as np, soundfile as sf
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sonification import sonification_igla, sonification_v3, sonification_v5, sonification_v6

#  name       file              n_fft  frequency band the image occupies (Hz)
VERSIONS = {
    "IGLA":    (sonification_igla, 1024, (0, 11025)),
    "v3":      (sonification_v3,   1024, (1000, 4000)),
    "v5":      (sonification_v5,   8192, (1000, 4000)),
    "v6":      (sonification_v6,   4096, (1000, 4000)),
    "v6_8192": (sonification_v6,   8192, (1000, 4000)),
}
SR, SEED, FOLDS = 22050, 42, 5
DATASET = r"D:\Documents\Iquisitionis\103\vehicle-type-recognition\Dataset"
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}


def list_images(dataset):
    """Every image once (exact duplicates dropped), with a balanced test fold for each."""
    rows, seen, dropped = [], {}, []
    for folder in sorted(d for d in Path(dataset).iterdir() if d.is_dir() and not d.name.startswith(".")):
        files = [f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in EXTS]
        for f in sorted(files, key=lambda f: (len(f.stem), f.stem)):
            h = hashlib.md5(f.read_bytes()).hexdigest()
            if h in seen:
                dropped.append(f"{folder.name}/{f.name} = {seen[h]}")
                continue
            seen[h] = f"{folder.name}/{f.name}"
            rows.append(dict(cls=folder.name, stem=f.stem, path=str(f)))
    y = [r["cls"] for r in rows]
    for k, (_, test) in enumerate(StratifiedKFold(FOLDS, shuffle=True, random_state=SEED).split(y, y)):
        for i in test:
            rows[i]["fold"] = k
    return rows, dropped


def save_spectrogram(wav, png, n_fft, band):
    """Saved audio -> spectrogram picture of the band the image occupies, nothing cut off."""
    y, _ = librosa.load(wav, sr=SR)
    db = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=n_fft, hop_length=n_fft // 2)), ref=np.max)
    freqs = librosa.fft_frequencies(sr=SR, n_fft=n_fft)
    x = (db[(freqs >= band[0]) & (freqs <= band[1])] + 80) / 80      # -80..0 dB -> 0..1
    if x.shape[0] > 224:
        x = cv2.resize(x, (x.shape[1], 224), interpolation=cv2.INTER_AREA)
    x = cv2.resize(x, (224, 224), interpolation=cv2.INTER_LINEAR).clip(0, 1)
    rgb = (matplotlib.colormaps["magma"](x[::-1])[..., :3] * 255).round().astype(np.uint8)
    cv2.imwrite(str(png), rgb[..., ::-1])


def process(job):
    row, versions, out = job
    for v in versions:
        module, n_fft, band = VERSIONS[v]
        wav = out / f"sonification_{v}_audio" / row["cls"] / f"{row['stem']}.wav"
        png = out / f"sonification_{v}_spectrogram" / row["cls"] / f"{row['stem']}.png"
        wav.parent.mkdir(parents=True, exist_ok=True); png.parent.mkdir(parents=True, exist_ok=True)
        module.image_to_spectrogram_audio(row["path"], wav, sr=SR, n_fft_out=n_fft, seed=SEED)
        save_spectrogram(wav, png, n_fft, band)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--output", required=True)
    ap.add_argument("--versions", nargs="+", choices=list(VERSIONS), default=list(VERSIONS))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    out = Path(args.output)
    if out.exists():
        sys.exit(f"{out} already exists; choose a new folder.")
    rows, dropped = list_images(args.dataset)
    print(f"{len(rows)} images, versions {args.versions}\nexact duplicates dropped: {dropped}", flush=True)
    out.mkdir(parents=True)
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["cls", "stem", "path", "fold"]); w.writeheader(); w.writerows(rows)
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(process, [(r, args.versions, out) for r in rows]), 1):
            if i % 20 == 0 or i == len(rows):
                print(f"{i}/{len(rows)} images, {time.time() - t0:.0f} s", flush=True)
    print("DONE", flush=True)
