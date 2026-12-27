"""E008: train/test folders of audio for notebooks/res1dNet31.ipynb. Plan: experiments/E008_pretrained_audio.md

    python experiments/E008/prepare_audio.py --fold 0        folds 0 to 4 can run at the same time

Output: data/E008_Audio_split/<version>/fold<k>/<train or test>/<class>/*.wav
phase_soni_v3: PhaseNet k, which never saw the test images of fold k, makes all the clips of fold k.
IGLA: copies of the E001 clips.
"""
import argparse, shutil, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "E005"))
import classify_audio as ca                      # first: it sets the thread limits and paths
import numpy as np
import soundfile as sf
import torch

OUT = ROOT / "data" / "E008_Audio_split"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, choices=range(ca.FOLDS), required=True)
    k = ap.parse_args().fold
    from phase_soni_v3 import load_data, reconstruct
    from unet import PhaseNet
    t0 = time.time()
    folders = {v: OUT / v / f"fold{k}" for v in ("phase_soni_v3", "IGLA")}
    ca.must_be_new(*folders.values())
    rows, fold, mags = load_data()
    model = PhaseNet().to(ca.dev)
    model.load_state_dict(torch.load(ROOT / "PhaseNet" / "phase_soni_v3_models" / f"fold{k}.pt",
                                     map_location=ca.dev, weights_only=True))
    for r, f, y in zip(rows, fold, reconstruct(model, mags).cpu().numpy()):
        place = Path("test" if f == k else "train") / r["cls"] / f"{r['stem']}.wav"
        for folder in folders.values():
            (folder / place).parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(folders["phase_soni_v3"] / place), y * (0.99 / max(np.abs(y).max(), 1e-9)), ca.SR)
        shutil.copy(ca.E001 / "sonification_IGLA_audio" / r["cls"] / f"{r['stem']}.wav", folders["IGLA"] / place)
    print(f"fold {k}: {len(rows)} clips per version, {(fold == k).sum()} of them test, {time.time() - t0:.0f} s")
