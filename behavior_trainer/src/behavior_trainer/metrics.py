"""Honest, non-oracle metrics for multi-label per-frame behaviour classification.

Design principle (carried over from the DeepEthogram post-mortem): NEVER report F1 at a
threshold fitted on the set being scored. We compute:
  - threshold-free per-class mAP and AUROC (the primary judge of rare classes),
  - per-class precision/recall/F1 at a FIXED 0.5 threshold,
  - per-class precision/recall/F1 at thresholds fitted on VALIDATION and applied elsewhere.

Checkpoint selection should use ``mAP_class_mean`` (threshold-free), not oracle F1.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _safe(fn, y, p):
    # need both classes present for AP/AUROC
    if y.min() == y.max():
        return float("nan")
    return float(fn(y, p))


def per_class_map_auroc(probs: np.ndarray, labels: np.ndarray) -> Dict[str, np.ndarray]:
    """probs, labels: (N, K). Returns dict of (K,) arrays: mAP, auroc."""
    # Defensive: a stray NaN/Inf prob (e.g. fp16 overflow in a heavy multi-stream net) must not
    # crash the whole validation epoch inside sklearn. Sanitize to finite values; a healthy run
    # (fp32/bf16) never triggers this.
    probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    K = probs.shape[1]
    mAP = np.array([_safe(average_precision_score, labels[:, k], probs[:, k]) for k in range(K)])
    auroc = np.array([_safe(roc_auc_score, labels[:, k], probs[:, k]) for k in range(K)])
    return {"mAP": mAP, "auroc": auroc}


def optimal_thresholds(probs: np.ndarray, labels: np.ndarray,
                       grid: Optional[np.ndarray] = None, beta: float = 1.0) -> np.ndarray:
    """Per-class threshold that maximises F-beta ON THIS SET. Use ONLY on validation data.

    beta=1 -> F1 (balanced). beta>1 favours recall (e.g. beta=2 for behaviour DETECTION, where
    missing a rare behaviour is worse than a false positive) -> picks lower thresholds on
    under-confident rare classes -> recovers recall.
    """
    if grid is None:
        grid = np.linspace(1e-4, 1 - 1e-4, 200)
    probs = np.nan_to_num(probs, nan=0.0, posinf=1.0, neginf=0.0)
    b2 = beta * beta
    K = probs.shape[1]
    thr = np.full(K, 0.5)
    for k in range(K):
        y = labels[:, k]
        if y.min() == y.max():
            continue
        p = probs[:, k]
        best_s, best_t = -1.0, 0.5
        for t in grid:
            pred = p >= t
            tp = np.sum(pred & (y == 1)); fp = np.sum(pred & (y == 0)); fn = np.sum(~pred & (y == 1))
            denom = (1 + b2) * tp + b2 * fn + fp
            s = ((1 + b2) * tp / denom) if denom > 0 else 0.0
            if s > best_s:
                best_s, best_t = s, t
        thr[k] = best_t
    return thr


def prf_at_thresholds(probs: np.ndarray, labels: np.ndarray, thresholds: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-class precision/recall/f1 at the given per-class thresholds. All (K,)."""
    pred = probs >= thresholds.reshape(1, -1)
    tp = np.sum(pred & (labels == 1), axis=0).astype(float)
    fp = np.sum(pred & (labels == 0), axis=0).astype(float)
    fn = np.sum(~pred & (labels == 1), axis=0).astype(float)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    return {"precision": precision, "recall": recall, "f1": f1}


@dataclass
class HonestReport:
    class_names: List[str]
    mAP: np.ndarray
    auroc: np.ndarray
    fixed: Dict[str, np.ndarray]           # precision/recall/f1 at 0.5
    val_thresh: Optional[Dict[str, np.ndarray]] = None   # at val-fitted thresholds
    thresholds_used: Optional[np.ndarray] = None
    extra: dict = field(default_factory=dict)

    def _mean_nobg(self, arr):
        return float(np.nanmean(arr[1:])) if len(arr) > 1 else float(np.nanmean(arr))

    def summary(self) -> Dict[str, float]:
        out = {
            "mAP_class_mean_nobg": self._mean_nobg(self.mAP),
            "auroc_class_mean_nobg": self._mean_nobg(self.auroc),
            "f1_fixed0.5_class_mean_nobg": self._mean_nobg(self.fixed["f1"]),
        }
        if self.val_thresh is not None:
            out["f1_valthresh_class_mean_nobg"] = self._mean_nobg(self.val_thresh["f1"])
            out["recall_valthresh_class_mean_nobg"] = self._mean_nobg(self.val_thresh["recall"])
        return out

    def to_rows(self) -> List[dict]:
        rows = []
        for k, name in enumerate(self.class_names):
            row = {"class": name, "mAP": float(self.mAP[k]), "auroc": float(self.auroc[k]),
                   "f1_fixed0.5": float(self.fixed["f1"][k]),
                   "precision_fixed0.5": float(self.fixed["precision"][k]),
                   "recall_fixed0.5": float(self.fixed["recall"][k])}
            if self.val_thresh is not None:
                row.update({"f1_valthresh": float(self.val_thresh["f1"][k]),
                            "precision_valthresh": float(self.val_thresh["precision"][k]),
                            "recall_valthresh": float(self.val_thresh["recall"][k]),
                            "threshold_val": float(self.thresholds_used[k])})
            rows.append(row)
        return rows


def build_honest_report(probs: np.ndarray, labels: np.ndarray, class_names: List[str],
                        val_thresholds: Optional[np.ndarray] = None) -> HonestReport:
    """Compute the honest report on (probs, labels). Pass val-fitted ``val_thresholds`` to
    also report metrics at deployment-realistic thresholds."""
    labels = (labels > 0).astype(np.int8)
    ma = per_class_map_auroc(probs, labels)
    K = probs.shape[1]
    fixed = prf_at_thresholds(probs, labels, np.full(K, 0.5))
    vt = None
    if val_thresholds is not None:
        vt = prf_at_thresholds(probs, labels, val_thresholds)
    return HonestReport(class_names=class_names, mAP=ma["mAP"], auroc=ma["auroc"],
                        fixed=fixed, val_thresh=vt, thresholds_used=val_thresholds)


def conservative_val_thresholds(probs: np.ndarray, labels: np.ndarray, beta: float = 2.0) -> np.ndarray:
    """Per-class decision thresholds fitted on VALIDATION, overriding the default 0.5 only where it
    genuinely helps: the class must be UNDER-detected at 0.5 (val recall < 0.5) AND the
    recall-favouring F-beta threshold must stay reasonably precise (val precision >= 0.5).
    Otherwise keep 0.5 (a low threshold on weak classes just explodes false positives).
    Used for deployment ethograms (webapp + predict)."""
    K = probs.shape[1]
    thr = np.full(K, 0.5, dtype=np.float32)
    tstar = optimal_thresholds(probs, labels, beta=beta)
    for k in range(K):
        pos = labels[:, k] == 1
        if pos.sum() == 0:
            continue
        rec05 = ((probs[:, k] >= 0.5) & pos).sum() / max(1, pos.sum())
        sel = probs[:, k] >= tstar[k]
        prec_s = (sel & pos).sum() / max(1, sel.sum())
        if rec05 < 0.5 and prec_s >= 0.5 and tstar[k] < 0.5:
            thr[k] = float(tstar[k])
    return thr
