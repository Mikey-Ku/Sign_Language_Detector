import os, argparse, math, yaml
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from src.data.landmark_dataset import LandmarkDataset
from src.models.mlp import MLP
from src.utils import set_seed, save_json, load_json, count_params

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/landmarks.yaml")
    return ap.parse_args()

def main():
    args = parse_args()
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))
    out_dir = Path(cfg["log"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_dir = Path(cfg["data"]["csv_dir"])
    labels = []
    for p in csv_dir.glob("*.csv"):
        import pandas as pd
        u = pd.read_csv(p)["label"].unique().tolist()
        labels.extend(u)
    labels = sorted(set(labels))
    label_to_idx = {l:i for i,l in enumerate(labels)}
    save_json(labels, out_dir / "labels.json")
    print(f"[INFO] Labels: {labels}")

    ds = LandmarkDataset(str(csv_dir), label_to_idx, two_hands=cfg["data"]["two_hands"], augment=cfg["data"]["augment"])
    n = len(ds)
    n_train = int(cfg["data"]["train_split"] * n)
    n_val = n - n_train
    train_ds, val_ds = random_split(ds, [n_train, n_val])

    dl_train = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["train"]["num_workers"])
    dl_val   = DataLoader(val_ds,   batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"])

    input_dim = ds.X.shape[1]
    num_classes = len(labels)
    model = MLP(input_dim, num_classes, hidden_sizes=tuple(cfg["model"]["hidden_sizes"]), dropout=cfg["model"]["dropout"])
    print(f"[INFO] Model params: {count_params(model):,}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["lr"]), weight_decay=float(cfg["train"]["weight_decay"]))
    best_val = math.inf
    patience = cfg["train"]["early_stop_patience"]
    bad = 0

    for epoch in range(1, cfg["train"]["epochs"]+1):
        model.train()
        tr_loss = 0.0
        for xb, yb in tqdm(dl_train, desc=f"Epoch {epoch}/{cfg['train']['epochs']} [train]"):
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            tr_loss += loss.item() * xb.size(0)
        tr_loss /= len(train_ds)

        model.eval()
        val_loss = 0.0
        all_preds, all_true = [], []
        with torch.no_grad():
            for xb, yb in tqdm(dl_val, desc=f"Epoch {epoch}/{cfg['train']['epochs']} [val]"):
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
                val_loss += loss.item() * xb.size(0)
                all_preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
                all_true.extend(yb.cpu().numpy().tolist())
        val_loss /= len(val_ds)

        print(f"Epoch {epoch} | train_loss={tr_loss:.4f}  val_loss={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            bad = 0
            torch.save(model.state_dict(), out_dir / "best.pt")
        else:
            bad += 1
            if bad >= patience:
                print("[INFO] Early stopping")
                break

    print(classification_report(all_true, all_preds, target_names=labels))
    cm = confusion_matrix(all_true, all_preds)
    np.save(out_dir / "confusion_matrix.npy", cm)

if __name__ == "__main__":
    main()
