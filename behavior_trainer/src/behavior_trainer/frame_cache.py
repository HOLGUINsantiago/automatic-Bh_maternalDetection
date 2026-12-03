"""Decode videos ONCE into a compact JPEG frame cache for fast random clip access (fine-tuning).

    python -m behavior_trainer.frame_cache --data maternal_dgx --out /path/frames_256
    python -m behavior_trainer.frame_cache --data heldout_dgx  --out /path/frames_256_heldout

Keeps every --step-th frame (default 2: the 16x2 V-JEPA clips only use even frames), the WHOLE frame
squashed to --res x --res (as the champion sees it), JPEG-encoded. Per video:
    <key>.bin   concatenated JPEG bytes
    <key>.npz   offsets (n_kept+1,), labels (n, K) int8 at full frame rate, n, step, split
Unreadable / missing frames replicate the last good one (as the other extractors). Resumable.
"""

import argparse
import os
from multiprocessing import Pool

import numpy as np

from .data.dataset import discover_records, load_split
from .extract_foundation import PKG_ROOT, read_labels


def cache_video(job):
    key, path, label_csv, class_names, split, out, res, step, quality = job
    import cv2
    cv2.setNumThreads(1)
    if os.path.isfile(os.path.join(out, f"{key}.npz")):
        return key, 0
    labels = read_labels(label_csv, class_names)
    n = len(labels)
    cap = cv2.VideoCapture(path)
    n_declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    last = np.zeros((res, res, 3), np.uint8)
    chunks, offsets, filled = [], [0], 0
    for pos in range(n):
        if pos % step:
            if not cap.grab() and pos + 1 < n_declared:
                cap.set(cv2.CAP_PROP_POS_FRAMES, pos + 1)
            continue
        ok, fr = cap.read()
        if ok and fr is not None:
            last = cv2.resize(fr, (res, res), interpolation=cv2.INTER_AREA)   # BGR, as imencode expects
        else:
            filled += 1
            if pos + 1 < n_declared:
                cap.set(cv2.CAP_PROP_POS_FRAMES, pos + 1)
        buf = cv2.imencode(".jpg", last, [cv2.IMWRITE_JPEG_QUALITY, quality])[1].tobytes()
        chunks.append(buf); offsets.append(offsets[-1] + len(buf))
    cap.release()
    tmp = os.path.join(out, f"{key}.bin.tmp")
    with open(tmp, "wb") as f:
        for b in chunks:
            f.write(b)
    os.replace(tmp, os.path.join(out, f"{key}.bin"))
    np.savez(os.path.join(out, f"{key}.npz"), offsets=np.asarray(offsets, np.int64), labels=labels,
             n=n, step=step, split=split)                       # written last = video complete
    return key, filled


class CachedVideo:
    """Random access to one cached video. Opened lazily (safe to create before DataLoader fork)."""

    def __init__(self, root: str, key: str):
        m = np.load(os.path.join(root, f"{key}.npz"))
        self.key, self.root = key, root
        self.offsets, self.labels = m["offsets"], m["labels"]
        self.n, self.step, self.split = int(m["n"]), int(m["step"]), str(m["split"])
        self.n_kept = len(self.offsets) - 1
        self._mm = None

    def frame(self, i: int) -> np.ndarray:
        """i-th KEPT frame (frame index i*step) as RGB uint8 (res, res, 3)."""
        import cv2
        if self._mm is None:
            self._mm = np.memmap(os.path.join(self.root, f"{self.key}.bin"), np.uint8, "r")
        b = np.asarray(self._mm[self.offsets[i]:self.offsets[i + 1]])
        return cv2.imdecode(b, cv2.IMREAD_COLOR)[:, :, ::-1]

    def clip(self, centre: int, frames: int = 16) -> np.ndarray:
        """frames kept frames around frame `centre` (kept-index centre//step - frames/2 ...), edge-replicated.
        With step 2 and 16 frames: frames centre-16 ... centre+14, as extract_vjepa."""
        ci, half = centre // self.step, frames // 2
        idx = np.clip(np.arange(ci - half, ci - half + frames), 0, self.n_kept - 1)
        return np.stack([self.frame(int(i)) for i in idx])


def open_cache(root: str, splits=None):
    keys = sorted(f[:-4] for f in os.listdir(root) if f.endswith(".npz"))
    vids = [CachedVideo(root, k) for k in keys]
    return [v for v in vids if splits is None or v.split in splits]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="maternal_dgx")
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--quality", type=int, default=90)
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()

    from omegaconf import OmegaConf
    dcfg = OmegaConf.load(os.path.join(PKG_ROOT, "configs", "data", f"{a.data}.yaml"))
    class_names = list(dcfg.class_names)
    records, split = discover_records(dcfg.data_path), load_split(dcfg.split_file)
    os.makedirs(a.out, exist_ok=True)
    jobs = [(k, records[k]["rgb"], records[k]["label"], class_names, sp, a.out, a.res, a.step, a.quality)
            for sp in a.splits.split(",") for k in split[sp] if k in records]
    print(f"[frame_cache] {len(jobs)} videos -> {a.out}", flush=True)
    done = 0
    with Pool(a.procs) as pool:
        for key, filled in pool.imap_unordered(cache_video, jobs):
            done += 1
            if filled:
                print(f"[frame_cache] {key}: {filled} unreadable frames replicated", flush=True)
            if done % 100 == 0:
                print(f"[frame_cache] {done}/{len(jobs)}", flush=True)
    print(f"[frame_cache] done: {done} videos", flush=True)


if __name__ == "__main__":
    main()
