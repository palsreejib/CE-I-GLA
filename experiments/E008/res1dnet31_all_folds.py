"""E008: notebooks/res1dNet31.ipynb repeated over all folds and 10 seeds. Plan: experiments/E008_pretrained_audio.md

    python experiments/E008/res1dnet31_all_folds.py extract --data vehicles_phase_soni_v3    (see DATA; can run at the same time)
    python experiments/E008/res1dnet31_all_folds.py run --data vehicles_phase_soni_v3
    python experiments/E008/res1dnet31_all_folds.py report

train_step, test_step and train are yours, imported from E001 where they were copied unchanged from resNet150.ipynb.
Same model, frozen layers, new head, 25 epochs, Adam, lr 0.001 and batch 32 as in the notebook. One shortcut: the frozen
layers always give the same output for a clip, so it is computed once (extract) instead of in every epoch.
If you unfreeze layers in the notebook, this shortcut no longer holds.
"""
import argparse, contextlib, io, json, os, sys, time
os.environ["TQDM_DISABLE"] = "1"                 # 25 progress lines x hundreds of trainings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments" / "E001"), str(ROOT / "PANNs")]
from resnet_all_versions import train
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch.utils.tensorboard import SummaryWriter
from torchvision.datasets import DatasetFolder
from res1dnet31 import res1dnet31, load_audio

device = "cuda"
WEIGHTS = ROOT / "data" / "pretrained" / "panns" / "Res1dNet31_mAP=0.365.pth"
SPLIT, BALLS = ROOT / "data" / "E008_Audio_split", ROOT / "data" / "E006_15Class" / "sonification_phase_soni_v3_audio"
FEATURES, RESULTS = ROOT / "data" / "E008_Features", ROOT / "experiments" / "E008" / "results"
BATCH_SIZE, NUM_EPOCHS, LR, SEEDS = 32, 25, 0.001, range(42, 52)
FOLDS = [SPLIT / "{}" / f"fold{k}" for k in range(5)]
#  name                            train/test folders, pretrained, random starts of the network
DATA = {
    "vehicles_phase_soni_v3":        ([Path(str(f).format("phase_soni_v3")) for f in FOLDS], True, 1),
    "vehicles_IGLA":                 ([Path(str(f).format("IGLA")) for f in FOLDS], True, 1),
    "vehicles_phase_soni_v3_random": ([Path(str(f).format("phase_soni_v3")) for f in FOLDS], False, 5),
    "balls_phase_soni_v3":           ([BALLS], True, 1),
}


def must_be_new(path):
    if path.exists():
        sys.exit(f"{path} already exists; nothing is overwritten.")


@torch.inference_mode()
def extract(name):
    folders, pretrained, starts = DATA[name]
    must_be_new(FEATURES / f"{name}.npz")
    FEATURES.mkdir(parents=True, exist_ok=True)
    out, t0 = {}, time.time()
    for s in range(starts):
        torch.manual_seed(s)
        model = res1dnet31(WEIGHTS if pretrained else None).to(device).eval()
        for k, folder in enumerate(folders):
            sets = {p: DatasetFolder(str(folder / p), loader=load_audio, extensions=(".wav",)) for p in ("train", "test")}
            if not pretrained:                   # an untrained network needs its BatchNorm set once; labels are not used
                norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm1d)]
                for m in norms:
                    m.reset_running_stats(); m.momentum = None; m.train()
                for x, _ in DataLoader(sets["train"], batch_size=16):
                    model.extract(x.to(device))
                for m in norms:
                    m.eval()
            for part, data in sets.items():
                x = torch.cat([model.extract(x.to(device)).cpu() for x, _ in DataLoader(data, batch_size=16)])   # 16: less GPU memory, same output
                out[f"x_{s}_{k}_{part}"], out[f"y_{k}_{part}"] = x.numpy(), np.array(data.targets)
                out[f"image_{k}_{part}"] = np.array([f"{Path(p).parent.name}/{Path(p).stem}" for p, _ in data.samples])
        out[f"fc1_weight_{s}"], out[f"fc1_bias_{s}"] = (p.cpu().numpy() for p in (model.fc1.weight, model.fc1.bias))
        print(f"{name}: network {s} done, {time.time() - t0:.0f} s", flush=True)
    out["classes"] = np.array(data.classes)
    np.savez(FEATURES / f"{name}.npz", **out)


def build_head(fc1_weight, fc1_bias, num_classes, seed):
    """Res1dNet31.classify(): dropout, the frozen fc1, and the new head."""
    fc1 = nn.Linear(2048, 2048)
    fc1.weight.data, fc1.bias.data = torch.from_numpy(fc1_weight), torch.from_numpy(fc1_bias)
    for param in fc1.parameters():
        param.requires_grad = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    return nn.Sequential(nn.Dropout(0.5), fc1, nn.ReLU(), nn.Linear(2048, num_classes)).to(device)


def run(name):
    folders, _, starts = DATA[name]
    must_be_new(RESULTS / "parts" / f"{name}.npz")
    (RESULTS / "parts").mkdir(parents=True, exist_ok=True)
    with np.load(FEATURES / f"{name}.npz") as d:
        d = {k: d[k] for k in d.files}
    images = np.concatenate([d[f"image_{k}_test"] for k in range(len(folders))])
    label = np.concatenate([d[f"y_{k}_test"] for k in range(len(folders))])
    guess, seen = np.zeros((len(SEEDS), len(label)), int), []
    for i, seed in enumerate(SEEDS):
        at = 0
        for k in range(len(folders)):
            s = i % starts                       # random control: 5 networks, each used by 2 seeds
            data = {p: TensorDataset(torch.from_numpy(d[f"x_{s}_{k}_{p}"]), torch.from_numpy(d[f"y_{k}_{p}"]).long()) for p in ("train", "test")}
            model = build_head(d[f"fc1_weight_{s}"], d[f"fc1_bias_{s}"], len(d["classes"]), seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed(seed)
            with contextlib.redirect_stdout(io.StringIO()):
                results = train(model=model, train_dataloader=DataLoader(data["train"], batch_size=BATCH_SIZE, shuffle=True),
                                test_dataloader=DataLoader(data["test"], batch_size=BATCH_SIZE, shuffle=False),
                                optimizer=torch.optim.Adam(params=model.parameters(), lr=LR),
                                loss_fn=nn.CrossEntropyLoss(), epochs=NUM_EPOCHS)
            model.eval()                         # final accuracy counted per clip, not per batch
            with torch.inference_mode():
                right = {p: model(t.tensors[0].to(device)).argmax(1).cpu().numpy() for p, t in data.items()}
            n = len(right["test"])
            guess[i, at:at + n] = right["test"]; at += n
            seen.append((right["train"] == d[f"y_{k}_train"]).mean())
            if seed == SEEDS[0]:
                with SummaryWriter(ROOT / "runs" / "E008" / f"{name}_fold{k}_seed{seed}") as tb:
                    for key, values in results.items():
                        for e, x in enumerate(values, 1):
                            tb.add_scalar(key, x, e)
        print(f"{name} | seed {seed} | training clips {100 * np.mean(seen[-len(folders):]):.1f}% | "
              f"test clips {100 * (guess[i] == label).mean():.1f}%", flush=True)
    np.savez(RESULTS / "parts" / f"{name}.npz", guess=guess, label=label, image=images, train_acc=np.mean(seen), classes=d["classes"])


def report():
    must_be_new(RESULTS / "RESULTS.md")
    part = {}
    for name in DATA:
        with np.load(RESULTS / "parts" / f"{name}.npz") as d:
            order = np.argsort(d["image"])
            part[name] = dict(guess=d["guess"][:, order], label=d["label"][order], image=d["image"][order],
                              train=float(d["train_acc"]), classes=list(d["classes"]))
    for v in ("vehicles_IGLA", "vehicles_phase_soni_v3_random"):
        assert (part[v]["image"] == part["vehicles_phase_soni_v3"]["image"]).all()

    # The small GRU on the same clips (E005 and E006, 64 pitches, 3 seeds)
    gru = {}
    for name, v in (("vehicles_phase_soni_v3", "phase_soni_v3"), ("vehicles_IGLA", "IGLA")):
        with np.load(ROOT / "experiments" / "E005" / "results" / "parts" / f"{v}__B.npz") as d:
            order = np.argsort(d["image"])
            assert (d["image"][order] == part[name]["image"]).all() and (d["label"][order] == part[name]["label"]).all()
            gru[name] = (d["prob"].argmax(2) == d["label"])[:, order].mean(0)
    import csv
    with open(ROOT / "data" / "E006_15Class" / "manifest.csv", newline="") as f:
        balls = np.array([f"{r['cls']}/{r['stem']}" for r in csv.DictReader(f) if r["split"] == "test"])
    order, right = np.argsort(balls), []
    for seed in (42, 43, 44):
        with np.load(ROOT / "experiments" / "E006" / "results" / "parts" / f"all_seed{seed}.npz") as d:
            assert (d["label"][order] == part["balls_phase_soni_v3"]["label"]).all()
            right.append((d["prob"].argmax(1) == d["label"])[order])
    assert (balls[order] == part["balls_phase_soni_v3"]["image"]).all()
    gru["balls_phase_soni_v3"] = np.mean(right, 0)

    def interval(x):
        boot = np.random.default_rng(42).integers(0, len(x), (10000, len(x)))
        lo, hi = np.percentile(100 * x[boot].mean(1), [2.5, 97.5])
        return "{:.1f}% ({:.1f} to {:.1f})".format(100 * x.mean(), lo, hi), "{:+.1f} ({:+.1f} to {:+.1f})".format(100 * x.mean(), lo, hi)

    right = {n: (p["guess"] == p["label"]).mean(0) for n, p in part.items()}
    lines = ["# E008 results: pretrained audio network on the raw waveform", "",
             "Plan: `experiments/E008_pretrained_audio.md`. Res1dNet31 (PANNs), frozen, new head trained for 25 epochs. 10 seeds. "
             "Brackets: 95% bootstrap interval over clips.", "",
             "| Run | Accuracy | Range over seeds | Macro F1 | On training clips | Small GRU, same clips |", "|---" * 6 + "|"]
    for n, p in part.items():
        by_seed = 100 * (p["guess"] == p["label"]).mean(1)
        f1 = np.mean([f1_score(p["label"], g, average="macro") for g in p["guess"]])
        lines.append(f"| {n} | {interval(right[n])[0]} | {by_seed.min():.1f} to {by_seed.max():.1f} | {f1:.3f} | {100 * p['train']:.1f}% | "
                     + (f"{100 * gru[n].mean():.1f}%" if n in gru else "-") + " |")
    v3 = right["vehicles_phase_soni_v3"]
    lines += ["", "## Differences (points, same clips)", "", "| Comparison | Difference |", "|---|---|",
              f"| Vehicles, phase_soni_v3: pretrained network minus GRU | {interval(v3 - gru['vehicles_phase_soni_v3'])[1]} |",
              f"| Vehicles, IGLA: pretrained network minus GRU | {interval(right['vehicles_IGLA'] - gru['vehicles_IGLA'])[1]} |",
              f"| Vehicles: phase_soni_v3 minus IGLA | {interval(v3 - right['vehicles_IGLA'])[1]} |",
              f"| Vehicles, phase_soni_v3: pretrained minus random weights | {interval(v3 - right['vehicles_phase_soni_v3_random'])[1]} |",
              f"| Balls, phase_soni_v3: pretrained network minus GRU | {interval(right['balls_phase_soni_v3'] - gru['balls_phase_soni_v3'])[1]} |"]
    for n in ("vehicles_phase_soni_v3", "vehicles_IGLA"):
        p = part[n]
        cm = np.mean([confusion_matrix(p["label"], g) for g in p["guess"]], 0)
        f1 = np.mean([f1_score(p["label"], g, average=None) for g in p["guess"]], 0)
        lines += ["", f"## Confusion, {n} (clips, averaged over seeds)", "",
                  "| True class | " + " | ".join(f"said {c}" for c in p["classes"]) + " | F1 |", "|---" * 6 + "|"]
        lines += [f"| {c} | " + " | ".join(f"{x:.1f}" for x in row) + f" | {f:.2f} |" for c, row, f in zip(p["classes"], cm, f1)]
    (RESULTS / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    (RESULTS / "config.json").write_text(json.dumps(dict(weights=WEIGHTS.name, epochs=NUM_EPOCHS, batch=BATCH_SIZE, lr=LR,
                                                         optimizer="Adam", seeds=list(SEEDS), torch=torch.__version__), indent=2))
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["extract", "run", "report"])
    ap.add_argument("--data", choices=list(DATA))
    a = ap.parse_args()
    if a.stage != "report" and not a.data:
        ap.error("extract and run need --data")
    t0 = time.time()
    report() if a.stage == "report" else {"extract": extract, "run": run}[a.stage](a.data)
    print(f"DONE in {time.time() - t0:.0f} s", flush=True)
