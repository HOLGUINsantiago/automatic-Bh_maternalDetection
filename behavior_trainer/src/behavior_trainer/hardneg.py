"""Hard-negative mining for shortcut-prone classes (e.g. Eat_drink: "near the feeder" != "eating").

The champion backbone learns an easy spatial shortcut for Eat_drink (mouse at the feeder -> predicts
eating) because on this cohort "near food" and "eating" are highly correlated -- so aggregate metrics
don't catch it, but full-session inference over-predicts eating whenever the animal lingers near food.

Fix (data side, no relabelling needed): find the frames the CURRENT model already confuses -- GROUND
TRUTH says the class is ABSENT but the model gives it a high probability -- and OVERSAMPLE them during
training (via the existing WeightedRandomSampler) so the network is forced to learn the fine
motion/posture distinction instead of the location shortcut. Complementary to adding an optic-flow
stream (motion is location-invariant).

The map is built from a per-class stage-1 logit cache (results/features/<feat>/<key>.npz), keyed by
video key -> boolean array over the CACHE frames (stride = extract_stride). ``sample_weights`` maps a
dataset frame index ``fi`` to its cache index via ``fi // stride``.
"""

import glob
import os
from typing import Dict

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build_hardneg_map(feat_dir: str, class_index, prob_threshold: float = 0.4,
                      split: str = "train") -> Dict[str, np.ndarray]:
    """Return {key: bool array (T_cache,)} marking hard-negative frames for one OR several classes.

    A frame is a hard-negative if, for ANY target class, GROUND TRUTH == 0 (class absent) AND model
    prob >= ``prob_threshold`` (model thinks it's present). ``class_index`` may be an int or a list of
    ints (e.g. [Eat_drink, Build] to attack both the near-food and the on-nest-vs-building confusions).

    Only videos whose cache ``split`` matches ``split`` are included. Requires a per-class logit cache.
    """
    idxs = [class_index] if isinstance(class_index, int) else list(class_index)
    out: Dict[str, np.ndarray] = {}
    files = [f for f in sorted(glob.glob(os.path.join(feat_dir, "*.npz")))
             if not os.path.basename(f).startswith("_")]
    for f in files:
        d = np.load(f, allow_pickle=True)
        if str(d["split"]) != split:
            continue
        logits = d["logits"].astype(np.float32)
        if logits.ndim != 2 or logits.shape[1] <= max(idxs):
            continue  # not a per-class logit cache (e.g. a rich multi-scale cache) -> skip
        mask = np.zeros(logits.shape[0], dtype=bool)
        for ci in idxs:
            prob = _sigmoid(logits[:, ci])
            gt = d["labels"][:, ci] > 0
            mask |= (prob >= prob_threshold) & (~gt)
        if mask.any():
            out[os.path.basename(f)[:-4]] = mask
    return out


def summarize(hardneg_map: Dict[str, np.ndarray]) -> dict:
    """Small summary for logging: #videos with hard-negs and total hard-neg frames."""
    n_frames = int(sum(int(m.sum()) for m in hardneg_map.values()))
    return {"videos": len(hardneg_map), "hardneg_frames": n_frames}
