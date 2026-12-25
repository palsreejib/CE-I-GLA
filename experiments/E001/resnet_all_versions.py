"""ResNet-152 on every sonification version. Based on notebooks/resNet150.ipynb.

train_step, test_step and train are copied unchanged from that notebook.
Changes outside the loop are marked "CHANGE 1" to "CHANGE 4".
"""
import argparse, csv, json, os, sys, time
from pathlib import Path
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"

# ======================= copied unchanged from resNet150.ipynb =======================
def train_step(model: torch.nn.Module, 
               dataloader: torch.utils.data.DataLoader, 
               loss_fn: torch.nn.Module, 
               optimizer: torch.optim.Optimizer):
    # Put model in train mode
    model.train()
    
    # Setup train loss and train accuracy values
    train_loss, train_acc = 0, 0
    
    # Loop through data loader data batches
    for batch, (X, y) in enumerate(dataloader):
        # Send data to target device
        X, y = X.to(device), y.to(device)

        # 1. Forward pass
        y_pred = model(X)

        # 2. Calculate  and accumulate loss
        loss = loss_fn(y_pred, y)
        train_loss += loss.item() 

        # 3. Optimizer zero grad
        optimizer.zero_grad()

        # 4. Loss backward
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

        # Calculate and accumulate accuracy metrics across all batches
        y_pred_class = torch.argmax(torch.softmax(y_pred, dim=1), dim=1)
        train_acc += (y_pred_class == y).sum().item()/len(y_pred)

    # Adjust metrics to get average loss and accuracy per batch 
    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)
    return train_loss, train_acc


def test_step(model: torch.nn.Module, 
              dataloader: torch.utils.data.DataLoader, 
              loss_fn: torch.nn.Module):
    # Put model in eval mode
    model.eval() 
    
    # Setup test loss and test accuracy values
    test_loss, test_acc = 0, 0
    
    # Turn on inference context manager
    with torch.inference_mode():
        # Loop through DataLoader batches
        for batch, (X, y) in enumerate(dataloader):
            # Send data to target device
            X, y = X.to(device), y.to(device)
    
            # 1. Forward pass
            test_pred_logits = model(X)

            # 2. Calculate and accumulate loss
            loss = loss_fn(test_pred_logits, y)
            test_loss += loss.item()
            
            # Calculate and accumulate accuracy
            test_pred_labels = test_pred_logits.argmax(dim=1)
            test_acc += ((test_pred_labels == y).sum().item()/len(test_pred_labels))
            
    # Adjust metrics to get average loss and accuracy per batch 
    test_loss = test_loss / len(dataloader)
    test_acc = test_acc / len(dataloader)
    return test_loss, test_acc


from tqdm.auto import tqdm

# 1. Take in various parameters required for training and test steps
def train(model: torch.nn.Module, 
          train_dataloader: torch.utils.data.DataLoader, 
          test_dataloader: torch.utils.data.DataLoader, 
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module = nn.CrossEntropyLoss(),
          epochs: int = 25):
    
    # 2. Create empty results dictionary
    results = {"train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": []
    }
    
    # 3. Loop through training and testing steps for a number of epochs
    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(model=model,
                                           dataloader=train_dataloader,
                                           loss_fn=loss_fn,
                                           optimizer=optimizer)
        test_loss, test_acc = test_step(model=model,
            dataloader=test_dataloader,
            loss_fn=loss_fn)
        
        # 4. Print out what's happening
        print(
            f"Epoch: {epoch+1} | "
            f"train_loss: {train_loss:.4f} | "
            f"train_acc: {train_acc:.4f} | "
            f"test_loss: {test_loss:.4f} | "
            f"test_acc: {test_acc:.4f}"
        )

        # 5. Update results dictionary
        # Ensure all data is moved to CPU and converted to float for storage
        results["train_loss"].append(train_loss.item() if isinstance(train_loss, torch.Tensor) else train_loss)
        results["train_acc"].append(train_acc.item() if isinstance(train_acc, torch.Tensor) else train_acc)
        results["test_loss"].append(test_loss.item() if isinstance(test_loss, torch.Tensor) else test_loss)
        results["test_acc"].append(test_acc.item() if isinstance(test_acc, torch.Tensor) else test_acc)

    # 6. Return the filled results at the end of the epochs
    return results

# ===================== end of copied code =====================

ROOT = Path(__file__).resolve().parents[2]
BATCH_SIZE, NUM_EPOCHS, LR = 32, 25, 0.001
weights = torchvision.models.ResNet152_Weights.IMAGENET1K_V2      # what .DEFAULT points to

# CHANGE 1: the spectrograms are already 224 x 224, so no resize + centre crop.
# The old transform kept only the middle 48% of the spectrogram's width.
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_model(num_classes, seed):
    model = torchvision.models.resnet152(weights=weights)
    for param in model.parameters():
        param.requires_grad = False

    # CHANGE 2: really freeze the BatchNorm layers. requires_grad=False does not stop
    # them: model.train() in train_step puts them back in training mode, where they use
    # and store each batch's own statistics. Here they ignore that call.
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.eval()
            m.train = lambda mode=True, m=m: m

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model.to(device)


def run(version, fold, seed, data, folds, epochs):
    ds = datasets.ImageFolder(data / f"sonification_{version}_spectrogram", transform=transform)
    test_fold = np.array([folds[Path(p).parent.name + "/" + Path(p).stem] for p, _ in ds.samples])
    # CHANGE 3: 5 folds instead of one 80/20 split, so every image is tested once.
    train_idx, test_idx = np.where(test_fold != fold)[0].tolist(), np.where(test_fold == fold)[0].tolist()
    train_dataloader = DataLoader(Subset(ds, train_idx), batch_size=BATCH_SIZE, shuffle=True)
    test_dataloader = DataLoader(Subset(ds, test_idx), batch_size=BATCH_SIZE, shuffle=False)

    model = build_model(len(ds.classes), seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params=model.parameters(), lr=LR)
    results = train(model=model, train_dataloader=train_dataloader, test_dataloader=test_dataloader,
                    optimizer=optimizer, loss_fn=loss_fn, epochs=epochs)

    # CHANGE 4: final accuracy counted per image. test_acc in the loop averages batches,
    # so the images in a small last batch count for more than the others.
    model.eval()
    predictions = []
    with torch.no_grad():
        for images, labels in test_dataloader:
            predictions.extend(model(images.to(device)).argmax(1).cpu().tolist())
    rows = [dict(version=version, seed=seed, fold=fold,
                 image=Path(ds.samples[i][0]).parent.name + "/" + Path(ds.samples[i][0]).stem,
                 true=ds.classes[ds.samples[i][1]], pred=ds.classes[p]) for i, p in zip(test_idx, predictions)]
    return results, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="output folder of sonification/controller.py")
    ap.add_argument("--results", required=True, help="new folder for the results")
    ap.add_argument("--versions", nargs="+", default=["IGLA", "v3", "v5", "v6", "v6_8192"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.results)
    if out.exists():
        sys.exit(f"{out} already exists; choose a new folder.")
    out.mkdir(parents=True)
    folds = {f"{r['cls']}/{r['stem']}": int(r["fold"]) for r in csv.DictReader(open(data / "manifest.csv"))}
    all_rows, t0 = [], time.time()
    for version in a.versions:
        for seed in a.seeds:
            for fold in a.folds:
                print(f"\n=== {version} | seed {seed} | fold {fold} | {time.time() - t0:.0f} s ===", flush=True)
                results, rows = run(version, fold, seed, data, folds, a.epochs)
                all_rows += rows
                with SummaryWriter(ROOT / "runs" / out.name / f"{version}_seed{seed}_fold{fold}") as tb:
                    for name, values in results.items():
                        for e, x in enumerate(values, 1):
                            tb.add_scalar(name, x, e)
        mine = [r for r in all_rows if r["version"] == version]
        print(f"\n##### {version}: {np.mean([r['true'] == r['pred'] for r in mine]):.1%} on {len(mine)} test predictions", flush=True)
        with open(out / "predictions.csv", "w", newline="") as f:
            w = csv.DictWriter(f, list(all_rows[0])); w.writeheader(); w.writerows(all_rows)
    json.dump(dict(weights=str(weights), seeds=a.seeds, folds=a.folds, epochs=a.epochs, lr=LR, batch=BATCH_SIZE,
                   optimizer="Adam", input="224x224, no crop", batchnorm="frozen", images=len(folds),
                   torch=torch.__version__), open(out / "config.json", "w"), indent=2)
    print("DONE", flush=True)
