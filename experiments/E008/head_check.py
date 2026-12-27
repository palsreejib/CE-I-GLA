"""E008 check: is the low score caused by too little training of the new head?

    python experiments/E008/head_check.py --data vehicles_phase_soni_v3

The head of the original plan: logistic regression trained to completion on the same frozen outputs.
Its strength is chosen by cross-validation inside the training clips. Test clips are never used to choose anything.
"""
import argparse, os, time
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(k, "2")
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "E008" / "results_head_check"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    name = ap.parse_args().data
    out = RESULTS / f"{name}.npz"
    assert not out.exists(), f"{out} already exists"
    t0, image, label, right, seen = time.time(), [], [], [], []
    with np.load(ROOT / "data" / "E008_Features" / f"{name}.npz") as d:
        folds = sum(k.startswith("x_0_") for k in d.files) // 2
        starts = sum(k.startswith("fc1_weight") for k in d.files)
        for k in range(folds):
            y, yt, ok = d[f"y_{k}_train"], d[f"y_{k}_test"], []
            for s in range(starts):
                model = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=np.logspace(-5, 0, 6), cv=3, max_iter=300, n_jobs=3))
                model.fit(d[f"x_{s}_{k}_train"], y)
                ok.append(model.predict(d[f"x_{s}_{k}_test"]) == yt)
                seen.append(model.score(d[f"x_{s}_{k}_train"], y))
            image.append(d[f"image_{k}_test"]); label.append(yt); right.append(np.mean(ok, 0))
    right, image = np.concatenate(right), np.concatenate(image)
    RESULTS.mkdir(exist_ok=True)
    np.savez(out, right=right, image=image, label=np.concatenate(label))
    boot = np.random.default_rng(42).integers(0, len(right), (10000, len(right)))
    lo, hi = np.percentile(100 * right[boot].mean(1), [2.5, 97.5])
    print(f"{name}: logistic regression {100 * right.mean():.1f}% ({lo:.1f} to {hi:.1f}), "
          f"training clips {100 * np.mean(seen):.1f}%, {time.time() - t0:.0f} s", flush=True)
