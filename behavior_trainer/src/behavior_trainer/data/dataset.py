"""Dataset for DeepEthogram-format DATA (video + per-frame multi-label CSV).

Reuses the existing DATA layout and SPLITS yaml unchanged:
    DATA/<key>/<key>.mp4
    DATA/<key>/<key>_labels.csv      # index + one binary column per class (multi-label)
    SPLITS/split_7.yaml              # {train,val,test: [key,...], metadata: {...}}

For the 2D two-stream, __getitem__ returns a channel-stacked clip of ``num_images``
consecutive RGB frames centred on the labelled frame (num_images*3, H, W) in [0,1], plus the
multi-label target (K,) of the centre frame. GPU augmentation/normalisation is applied later,
per batch, so it stays coherent across the stacked frames (important for the flow generator).
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import Dataset


def load_split(split_file: str) -> Dict[str, List[str]]:
    with open(split_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return {k: [str(x) for x in data.get(k, [])] for k in ("train", "val", "test")}


def discover_records(data_path) -> Dict[str, Dict[str, str]]:
    """Map key -> {'rgb': mp4, 'label': csv} for every DATA subdir that has both.

    ``data_path`` may be a single root or a LIST of roots (e.g. training DATA + a new cohort's DATA);
    later roots do not overwrite earlier keys, so the base cohort wins on any key collision."""
    roots = [data_path] if isinstance(data_path, (str, os.PathLike)) else list(data_path)
    records = {}
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for key in sorted(os.listdir(root)):
            if key in records:
                continue
            d = os.path.join(root, key)
            if not os.path.isdir(d):
                continue
            mp4 = os.path.join(d, f"{key}.mp4")
            csv = os.path.join(d, f"{key}_labels.csv")
            if not os.path.isfile(mp4):
                cands = [f for f in os.listdir(d) if f.endswith((".mp4", ".avi"))]
                mp4 = os.path.join(d, cands[0]) if cands else mp4
            if os.path.isfile(mp4) and os.path.isfile(csv):
                records[key] = {"rgb": mp4, "label": csv}
    return records


def _read_stack(path: str, indices: List[int], resize: int) -> np.ndarray:
    """Open a video, read the (non-decreasing) frame window, release it, return (T,H,W,3) uint8 RGB.

    STATELESS on purpose: a WeightedRandomSampler jumps across hundreds of videos, so caching an
    open VideoCapture per video (per worker) leaks ffmpeg decoder buffers until 'get_buffer() failed'.
    Opening+releasing per read costs a little but is leak-free and robust to corrupt frames.
    Set env BEHAVIOR_USE_DECORD=1 to use decord (faster, but can hang on some Windows mp4s).
    """
    if os.environ.get("BEHAVIOR_USE_DECORD", "0") == "1":
        try:
            import decord
            decord.bridge.set_bridge("native")
            vr = decord.VideoReader(path)
            arr = vr.get_batch(indices).asnumpy()
            del vr
            return arr
        except Exception:
            pass

    import cv2
    cap = cv2.VideoCapture(path)
    try:
        cache, last, wanted = {}, None, set(indices)
        cap.set(cv2.CAP_PROP_POS_FRAMES, indices[0])
        for target in range(indices[0], indices[-1] + 1):
            try:
                ok, fr = cap.read()
            except Exception:
                ok, fr = False, None
            if ok and fr is not None:
                last = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            if target in wanted and last is not None:
                cache[target] = last
        if last is None:  # whole read failed -> black frames
            last = np.zeros((resize, resize, 3), dtype=np.uint8)
        return np.stack([cache.get(idx, last) for idx in indices], axis=0)
    finally:
        cap.release()


class VideoBehaviorDataset(Dataset):
    def __init__(self, data_path: str, keys: List[str], class_names: List[str],
                 num_images: int = 11, stride: int = 1, resize: int = 224,
                 records: Optional[Dict] = None):
        self.data_path = data_path
        self.class_names = list(class_names)
        self.K = len(class_names)
        self.num_images = num_images
        self.resize = resize
        self.records = records or discover_records(data_path)

        self.keys: List[str] = []
        self.labels: Dict[str, np.ndarray] = {}
        self.lengths: Dict[str, int] = {}
        self.index: List[Tuple[str, int]] = []  # (key, frame_idx)

        for key in keys:
            rec = self.records.get(key)
            if rec is None:
                continue
            df = pd.read_csv(rec["label"], index_col=0)
            y = np.zeros((len(df), self.K), dtype=np.int8)
            for k, c in enumerate(self.class_names):
                if c in df.columns:
                    y[:, k] = (pd.to_numeric(df[c], errors="coerce").fillna(0).to_numpy() > 0).astype(np.int8)
            self.labels[key] = y
            self.lengths[key] = len(df)
            self.keys.append(key)
            for fi in range(0, len(df), stride):
                self.index.append((key, fi))

    # ---- class statistics for loss weighting / oversampling ----
    def class_pos_neg(self) -> Tuple[np.ndarray, np.ndarray]:
        pos = np.zeros(self.K, dtype=np.int64)
        total = 0
        for key in self.keys:
            y = self.labels[key]
            pos += y.sum(axis=0)
            total += len(y)
        neg = total - pos
        return pos, neg

    def sample_weights(self, oversampling_exp: float = 0.0,
                       hardneg_map: Optional[Dict[str, np.ndarray]] = None,
                       hardneg_stride: int = 4, hardneg_boost: float = 1.0) -> np.ndarray:
        """Per-sample weight for a WeightedRandomSampler, favouring rare-class frames.

        If ``hardneg_map`` is given (key -> bool array over CACHE frames) and ``hardneg_boost`` > 1,
        frames the model confuses (a shortcut-prone class present in the map) are additionally
        oversampled by ``hardneg_boost`` so the network sees them more and learns the hard cases.
        A dataset frame index ``fi`` maps to its cache index via ``fi // hardneg_stride``.
        """
        pos, neg = self.class_pos_neg()
        freq = np.clip(pos / max(1, pos.sum()), 1e-8, None)
        class_w = (1.0 / freq) ** oversampling_exp
        use_hn = hardneg_map is not None and hardneg_boost > 1.0
        w = np.ones(len(self.index), dtype=np.float64)
        for i, (key, fi) in enumerate(self.index):
            y = self.labels[key][fi]
            active = np.where(y > 0)[0]
            w[i] = class_w[active].max() if active.size else class_w.min()
            if use_hn:
                m = hardneg_map.get(key)
                if m is not None and len(m) and m[min(fi // hardneg_stride, len(m) - 1)]:
                    w[i] *= hardneg_boost
        return w

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i: int):
        key, fi = self.index[i]
        n = self.lengths[key]
        half = self.num_images // 2
        idxs = [min(max(fi + off, 0), n - 1) for off in range(-half, half + 1)]
        frames = _read_stack(self.records[key]["rgb"], idxs, self.resize)  # (T,H,W,3) uint8

        import cv2
        if frames.shape[1] != self.resize or frames.shape[2] != self.resize:
            frames = np.stack([cv2.resize(f, (self.resize, self.resize)) for f in frames], axis=0)
        # (T,H,W,3) -> stacked channels (T*3, H, W), float [0,1]
        x = torch.from_numpy(frames).float().div_(255.0).permute(0, 3, 1, 2).reshape(-1, self.resize, self.resize)
        y = torch.from_numpy(self.labels[key][fi].astype(np.float32))
        return x, y
