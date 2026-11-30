"""Dataset over cached per-frame feature sequences (stage-2 temporal head training).

Reads results/features/<name>/<key>.npz (logits (T,K) + labels (T,K)) written by extract_features.
Training uses random fixed-length windows (batchable); val/test use whole videos (batch_size=1).
Returns feature (T, D) float and label (K, T) int (ignore_index=-1 on padded frames).
"""

import glob
import os
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    def __init__(self, feat_dir: str, split: str, window: Optional[int] = None):
        self.window = window
        self.files: List[str] = []
        for f in sorted(glob.glob(os.path.join(feat_dir, "*.npz"))):
            if os.path.basename(f).startswith("_"):
                continue
            d = np.load(f, allow_pickle=True)
            if str(d["split"]) == split:
                self.files.append(f)
        if not self.files:
            raise RuntimeError(f"No feature sequences for split '{split}' in {feat_dir}")
        self.K = int(np.load(self.files[0])["labels"].shape[1])

    def class_pos_neg(self) -> Tuple[np.ndarray, np.ndarray]:
        pos = np.zeros(self.K, np.int64); total = 0
        for f in self.files:
            y = np.load(f)["labels"]
            pos += (y > 0).sum(0); total += len(y)
        return pos, total - pos

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        d = np.load(self.files[i])
        feat = d["logits"].astype(np.float32)          # (T, D)
        lab = (d["labels"] > 0).astype(np.int64)       # (T, K)
        T = feat.shape[0]
        if self.window and T >= self.window:           # random window (train)
            s = np.random.randint(0, T - self.window + 1)
            feat, lab = feat[s:s + self.window], lab[s:s + self.window]
        elif self.window and T < self.window:          # pad short videos, ignore padding in loss
            padT = self.window - T
            feat = np.concatenate([feat, np.zeros((padT, feat.shape[1]), np.float32)], 0)
            lab = np.concatenate([lab, np.full((padT, self.K), -1, np.int64)], 0)
        x = torch.from_numpy(feat)                      # (T, D)
        y = torch.from_numpy(lab).transpose(0, 1)       # (K, T)
        return x, y
