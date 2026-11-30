import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import yaml
from omegaconf import OmegaConf
from sklearn.metrics import average_precision_score, roc_auc_score

from deepethogram import projects
from deepethogram.configuration import make_config
from deepethogram.sequence.inference import sequence_inference


def _load_split(split_file: Path) -> Dict:
    with split_file.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_test_keys(split_data: Dict) -> List[str]:
    test_obj = split_data.get("test", [])
    if isinstance(test_obj, list):
        return [str(x) for x in test_obj]
    if isinstance(test_obj, dict):
        return [str(k) for k in test_obj.keys()]
    raise ValueError(f"Unsupported split['test'] format: {type(test_obj)}")


def _to_float_array(df: pd.DataFrame, class_names: List[str]) -> np.ndarray:
    cols = []
    for cname in class_names:
        if cname in df.columns:
            cols.append(pd.to_numeric(df[cname], errors="coerce").fillna(0.0).to_numpy(dtype=float))
        else:
            cols.append(np.zeros(len(df), dtype=float))
    return np.stack(cols, axis=1)


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros_like(a, dtype=float)
    mask = b > 0
    out[mask] = a[mask] / b[mask]
    return out


def evaluate_sequence_checkpoint(
    project_path: Path,
    run_dir: Path,
    checkpoint: Path,
    split_file: Path,
    overwrite_inference: bool,
) -> Path:
    out_dir = run_dir / "test_eval_sequence_split7_final"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_json = out_dir / "test_metrics_summary_sequence.json"
    per_class_csv = out_dir / "test_metrics_per_class_sequence.csv"

    cfg = OmegaConf.load(run_dir / "config.yaml")
    cfg.run.dir = str(out_dir)

    # Build an inference config from project defaults, then align with run config.
    infer_cfg = make_config(
        project_path=str(project_path),
        config_list=["config", "augs", "model/sequence", "model/feature_extractor", "inference", "postprocessor"],
        run_type="inference",
        model="sequence",
        use_command_line=False,
        preset="deg_m",
    )

    infer_cfg.sequence = OmegaConf.merge(infer_cfg.sequence, cfg.sequence)
    infer_cfg.feature_extractor = OmegaConf.merge(infer_cfg.feature_extractor, cfg.feature_extractor)
    infer_cfg.sequence.weights = str(checkpoint)
    infer_cfg.sequence.latent_name = cfg.sequence.latent_name
    infer_cfg.sequence.output_name = cfg.sequence.output_name

    infer_cfg.inference.use_loaded_model_cfg = True
    infer_cfg.inference.overwrite = bool(overwrite_inference)
    infer_cfg.inference.ignore_error = True

    infer_cfg.postprocessor.min_bout_length = int(cfg.postprocessor.min_bout_length)

    split_data = _load_split(split_file)
    test_keys = _resolve_test_keys(split_data)

    records_all = projects.get_records_from_datadir(str(cfg.project.data_path))
    records = projects.filter_records_for_filetypes(records_all, ["rgb", "label"])

    test_records = [records[k] for k in test_keys if k in records]
    test_dirs = [str(Path(r["rgb"]).parent) for r in test_records]

    infer_cfg.inference.directory_list = test_dirs

    print("[***] Running sequence inference on test split ...")
    print(f"    checkpoint: {checkpoint}")
    print(f"    test videos (with labels): {len(test_dirs)} / {len(test_keys)}")
    print(f"    overwrite inference outputs: {infer_cfg.inference.overwrite}")

    sequence_inference(infer_cfg)

    class_names = list(cfg.project.class_names)
    n_classes = len(class_names)

    tp = np.zeros(n_classes, dtype=np.int64)
    fp = np.zeros(n_classes, dtype=np.int64)
    fn = np.zeros(n_classes, dtype=np.int64)
    tn = np.zeros(n_classes, dtype=np.int64)

    # Fixed-0.5 threshold counters (honest, distribution-agnostic reference).
    tp5 = np.zeros(n_classes, dtype=np.int64)
    fp5 = np.zeros(n_classes, dtype=np.int64)
    fn5 = np.zeros(n_classes, dtype=np.int64)
    tn5 = np.zeros(n_classes, dtype=np.int64)

    # Accumulate probs/labels for threshold-free metrics (mAP, AUROC).
    all_probs: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    total_frames = 0
    used_videos = 0
    skipped_missing_output = 0
    skipped_missing_group = 0

    # sequence output group name: explicit output_name or arch fallback.
    output_group = cfg.sequence.output_name if cfg.sequence.output_name not in [None, "null"] else cfg.sequence.arch

    for rec in test_records:
        output_file = Path(rec["output"])
        label_file = Path(rec["label"])

        if not output_file.is_file() or not label_file.is_file():
            skipped_missing_output += 1
            continue

        with h5py.File(output_file, "r") as f:
            if output_group not in f:
                skipped_missing_group += 1
                continue
            grp = f[output_group]
            p = np.asarray(grp["P"], dtype=float)
            thresholds = np.asarray(grp["thresholds"], dtype=float)

        df = pd.read_csv(label_file, index_col=0)
        y = _to_float_array(df, class_names)

        n = min(len(y), len(p))
        if n <= 0:
            continue

        y_true = (y[:n, :] > 0).astype(np.int8)
        y_pred = (p[:n, :] >= thresholds.reshape(1, -1)).astype(np.int8)

        tp += np.sum((y_true == 1) & (y_pred == 1), axis=0)
        fp += np.sum((y_true == 0) & (y_pred == 1), axis=0)
        fn += np.sum((y_true == 1) & (y_pred == 0), axis=0)
        tn += np.sum((y_true == 0) & (y_pred == 0), axis=0)

        # fixed 0.5 threshold
        y_pred5 = (p[:n, :] >= 0.5).astype(np.int8)
        tp5 += np.sum((y_true == 1) & (y_pred5 == 1), axis=0)
        fp5 += np.sum((y_true == 0) & (y_pred5 == 1), axis=0)
        fn5 += np.sum((y_true == 1) & (y_pred5 == 0), axis=0)
        tn5 += np.sum((y_true == 0) & (y_pred5 == 0), axis=0)

        all_probs.append(p[:n, :].astype(np.float32))
        all_labels.append(y_true)

        total_frames += int(n)
        used_videos += 1

    precision = _safe_div(tp.astype(float), (tp + fp).astype(float))
    recall = _safe_div(tp.astype(float), (tp + fn).astype(float))
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    acc = _safe_div((tp + tn).astype(float), (tp + tn + fp + fn).astype(float))

    # fixed-0.5 threshold metrics
    precision5 = _safe_div(tp5.astype(float), (tp5 + fp5).astype(float))
    recall5 = _safe_div(tp5.astype(float), (tp5 + fn5).astype(float))
    f1_5 = _safe_div(2.0 * precision5 * recall5, precision5 + recall5)

    # threshold-free metrics (mAP, AUROC) from accumulated probs/labels
    mAP = np.zeros(n_classes, dtype=float)
    auroc = np.zeros(n_classes, dtype=float)
    if all_probs:
        probs_all = np.concatenate(all_probs, axis=0)
        labels_all = np.concatenate(all_labels, axis=0)
        for i in range(n_classes):
            yc = labels_all[:, i]
            pc = probs_all[:, i]
            if yc.min() != yc.max():  # need both classes present
                mAP[i] = float(average_precision_score(yc, pc))
                auroc[i] = float(roc_auc_score(yc, pc))
            else:
                mAP[i] = float("nan")
                auroc[i] = float("nan")

    support_pos = (tp + fn).astype(int)
    prevalence = _safe_div((tp + fn).astype(float), (tp + tn + fp + fn).astype(float))

    nonbg_slice = slice(1, None) if n_classes > 1 else slice(0, None)

    rows = []
    for i, cname in enumerate(class_names):
        rows.append(
            {
                "class": cname,
                "f1": float(f1[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "accuracy": float(acc[i]),
                "f1_fixed0.5": float(f1_5[i]),
                "precision_fixed0.5": float(precision5[i]),
                "recall_fixed0.5": float(recall5[i]),
                "mAP": float(mAP[i]),
                "auroc": float(auroc[i]),
                "tp": int(tp[i]),
                "fp": int(fp[i]),
                "fn": int(fn[i]),
                "tn": int(tn[i]),
                "support_pos": int(support_pos[i]),
                "prevalence": float(prevalence[i]),
            }
        )

    pd.DataFrame(rows).to_csv(per_class_csv, index=False)

    overall_correct = int(np.sum(tp + tn))
    overall_total = int(np.sum(tp + tn + fp + fn))

    summary = {
        "project_path": str(project_path),
        "run_dir": str(run_dir),
        "checkpoint": str(checkpoint),
        "split_file": str(split_file),
        "output_group": output_group,
        "videos_test_split": int(len(test_keys)),
        "videos_used_with_labels": int(used_videos),
        "videos_skipped_missing_output_or_label": int(skipped_missing_output),
        "videos_skipped_missing_sequence_group": int(skipped_missing_group),
        "total_frames_compared": int(total_frames),
        "accuracy_overall": float(overall_correct / overall_total) if overall_total > 0 else 0.0,
        "f1_class_mean": float(np.mean(f1)),
        "f1_class_mean_nobg": float(np.mean(f1[nonbg_slice])) if n_classes > 1 else float(np.mean(f1)),
        "f1_class_mean_nobg_fixed0.5": float(np.mean(f1_5[nonbg_slice])) if n_classes > 1 else float(np.mean(f1_5)),
        "mAP_class_mean_nobg": float(np.nanmean(mAP[nonbg_slice])) if n_classes > 1 else float(np.nanmean(mAP)),
        "auroc_class_mean_nobg": float(np.nanmean(auroc[nonbg_slice])) if n_classes > 1 else float(np.nanmean(auroc)),
        "f1_by_class": {c: float(v) for c, v in zip(class_names, f1)},
        "precision_by_class": {c: float(v) for c, v in zip(class_names, precision)},
        "recall_by_class": {c: float(v) for c, v in zip(class_names, recall)},
        "mAP_by_class": {c: float(v) for c, v in zip(class_names, mAP)},
        "auroc_by_class": {c: float(v) for c, v in zip(class_names, auroc)},
        "per_class_csv": str(per_class_csv),
    }

    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {summary_json}")
    print(f"Saved: {per_class_csv}")

    return summary_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate sequence checkpoint on test split using per-frame labels")
    parser.add_argument("--project-path", required=True)
    parser.add_argument("--run-dir", required=True, help="Sequence training run directory")
    parser.add_argument("--checkpoint", default=None, help="Sequence checkpoint path; defaults to best val f1_class_mean")
    parser.add_argument("--split-file", default=None, help="Split YAML with test set; defaults to run config split.file")
    parser.add_argument("--overwrite-inference", action="store_true", help="Force rewriting sequence outputs in output.h5")
    return parser.parse_args()


def _resolve_best_checkpoint(run_dir: Path) -> Path:
    metrics_h5 = run_dir / "classification_metrics.h5"
    ckpt_dir = run_dir / "lightning_checkpoints"
    with h5py.File(metrics_h5, "r") as f:
        arr = np.asarray(f["val"]["f1_class_mean"], dtype=float)
        best_epoch = int(np.nanargmax(arr))

    candidates = sorted(ckpt_dir.glob(f"epoch={best_epoch}-*.ckpt"))
    if candidates:
        return candidates[0]

    last_ckpt = ckpt_dir / "last.ckpt"
    if last_ckpt.is_file():
        return last_ckpt

    epoch_ckpts = sorted(ckpt_dir.glob("epoch=*.ckpt"))
    if epoch_ckpts:
        return epoch_ckpts[-1]

    raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")


if __name__ == "__main__":
    args = parse_args()
    run_dir = Path(args.run_dir)
    cfg = OmegaConf.load(run_dir / "config.yaml")

    checkpoint = Path(args.checkpoint) if args.checkpoint else _resolve_best_checkpoint(run_dir)
    split_file = Path(args.split_file) if args.split_file else Path(str(cfg.split.file))

    evaluate_sequence_checkpoint(
        project_path=Path(args.project_path),
        run_dir=run_dir,
        checkpoint=checkpoint,
        split_file=split_file,
        overwrite_inference=bool(args.overwrite_inference),
    )
