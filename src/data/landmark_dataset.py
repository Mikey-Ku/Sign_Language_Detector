from __future__ import annotations
import os
from glob import glob
from typing import Tuple, Dict
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

class LandmarkDataset(Dataset):
    # Loads concatenated CSV files containing MediaPipe hand landmarks + label.
    # Expects columns k0..k125 for two hands (2*21*3=126), zero-padded if one hand only.
    def __init__(self, csv_dir: str, label_to_idx: Dict[str,int], two_hands: bool=True, augment: dict|None=None):
        self.paths = sorted(glob(os.path.join(csv_dir, "*.csv")))
        if not self.paths:
            raise FileNotFoundError(f"No CSVs found in {csv_dir}. Run scripts/collect_data.py first.")
        self.two_hands = two_hands
        self.augment = augment or {}
        self.label_to_idx = label_to_idx

        dfs = []
        for p in self.paths:
            df = pd.read_csv(p)
            dfs.append(df)
        self.df = pd.concat(dfs, axis=0, ignore_index=True)

        expected_coords = 2*21*3 if self.two_hands else 21*3
        expected_cols = [f"k{i}" for i in range(expected_coords)] + ["label"]
        missing = [c for c in expected_cols if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing columns in CSVs: {missing[:6]} ...")

        self.df["y"] = self.df["label"].map(self.label_to_idx)
        if self.df["y"].isna().any():
            bad = self.df[self.df["y"].isna()]["label"].unique()
            raise ValueError(f"Found labels not in label map: {bad}")

        self.X = self.df[[f"k{i}" for i in range(expected_cols.index('label'))]].astype(np.float32).values
        self.y = self.df["y"].astype(int).values

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.X[idx].copy()
        y = self.y[idx]

        m = x.mean()
        s = x.std() if x.std() > 1e-6 else 1.0
        x = (x - m) / s

        if self.augment.get("jitter_std", 0) > 0:
            x = x + np.random.normal(0, self.augment["jitter_std"], size=x.shape).astype(np.float32)
        if self.augment.get("random_flip", False):
            if np.random.rand() < 0.5:
                x[0::3] *= -1

        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)
