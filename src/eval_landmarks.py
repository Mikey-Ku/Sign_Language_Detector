import argparse, yaml, torch
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
from torch.utils.data import DataLoader
from src.data.landmark_dataset import LandmarkDataset
from src.models.mlp import MLP
from src.utils import load_json

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="configs/landmarks.yaml")
    ap.add_argument("--model", type=str, default="runs/landmarks/best.pt")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    out_dir = Path(cfg["log"]["out_dir"])
    labels = load_json(out_dir / "labels.json")
    label_to_idx = {l:i for i,l in enumerate(labels)}

    ds = LandmarkDataset(cfg["data"]["csv_dir"], label_to_idx, two_hands=cfg["data"]["two_hands"], augment={})
    dl = DataLoader(ds, batch_size=256, shuffle=False)

    input_dim = ds.X.shape[1]
    model = MLP(input_dim, len(labels), hidden_sizes=tuple(cfg["model"]["hidden_sizes"]), dropout=cfg["model"]["dropout"])
    model.load_state_dict(torch.load(args.model, map_location="cpu"))
    model.eval()

    all_true, all_pred = [], []
    with torch.no_grad():
        for xb, yb in dl:
            logits = model(xb)
            pred = logits.argmax(dim=1).numpy().tolist()
            all_pred.extend(pred)
            all_true.extend(yb.numpy().tolist())

    print(classification_report(all_true, all_pred, target_names=labels))
    cm = confusion_matrix(all_true, all_pred)
    np.set_printoptions(linewidth=120)
    print("Confusion matrix:\n", cm)

if __name__ == "__main__":
    main()
