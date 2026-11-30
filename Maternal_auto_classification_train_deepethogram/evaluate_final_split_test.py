import argparse
import json
import shutil
from pathlib import Path
from typing import Tuple

import cv2
import h5py
import numpy as np
import yaml
from omegaconf import OmegaConf

from deepethogram import utils
from deepethogram.base import get_trainer_from_cfg
from deepethogram.data.datasets import get_datasets_from_cfg
from deepethogram.feature_extractor.train import (
    HiddenTwoStreamLightning,
    build_model_from_cfg,
    get_criterion,
    get_metrics,
)
from deepethogram.stoppers import get_stopper

from report_honest_metrics import build_report, write_outputs, _print_report
from train_fe_two_phase import install_robust_getitem, restore_robust_getitem


def _is_readable_video(video_path: str) -> bool:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return False
    ok, _ = cap.read()
    cap.release()
    return bool(ok)


def _build_filtered_split_yaml(run_dir: Path, out_dir: Path) -> Tuple[Path, int, int]:
    original_split = run_dir / "split.yaml"
    filtered_split = out_dir / "split_filtered.yaml"
    shutil.copyfile(original_split, filtered_split)

    with filtered_split.open("r", encoding="utf-8") as f:
        split_data = yaml.safe_load(f)

    test_records = split_data.get("test", {})
    kept = {}
    dropped = 0
    for key, rec in test_records.items():
        rgb = rec.get("rgb", "")
        if rgb and _is_readable_video(rgb):
            kept[key] = rec
        else:
            dropped += 1

    split_data["test"] = kept
    with filtered_split.open("w", encoding="utf-8") as f:
        yaml.safe_dump(split_data, f, sort_keys=False)

    return filtered_split, len(kept), dropped


def evaluate_checkpoint(run_dir: Path, checkpoint: Path, test_batches: float, num_workers: int = 0) -> Path:
    out_dir = run_dir / "test_eval_split7_final"
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_h5 = out_dir / "classification_metrics.h5"
    if metrics_h5.exists():
        metrics_h5.unlink()
    summary_json = out_dir / "test_metrics_summary.json"
    if summary_json.exists():
        summary_json.unlink()

    cfg = OmegaConf.load(run_dir / "config.yaml")
    cfg.run.dir = str(out_dir)
    cfg.feature_extractor.weights = str(checkpoint)

    filtered_split_file, kept_test_videos, dropped_test_videos = _build_filtered_split_yaml(run_dir, out_dir)
    cfg.split.file = str(filtered_split_file)
    cfg.split.reload = True

    cfg.compute.metrics_workers = 0
    # num_workers controls parallel video decode. 0 is crash-proof on low-page-file Windows but
    # very slow (sequential decode of ~150k frames = hours). A few workers speed it up a lot; the
    # WinError 1455 page-file crash mainly bit long multi-epoch training, less so a single pass.
    cfg.compute.num_workers = int(num_workers)
    cfg.train.viz_examples = 0
    cfg.train.viz_metrics = False

    cfg.train.steps_per_epoch.train = 1.0
    cfg.train.steps_per_epoch.val = 1.0
    cfg.train.steps_per_epoch.test = test_batches

    datasets, data_info = get_datasets_from_cfg(
        cfg,
        model_type="feature_extractor",
        input_images=cfg.feature_extractor.n_flows + 1,
    )

    _, spatial_classifier, _, _, model = build_model_from_cfg(
        cfg,
        pos=data_info["pos"],
        neg=data_info["neg"],
    )

    metrics = get_metrics(
        str(out_dir),
        num_classes=len(cfg.project.class_names),
        num_parameters=utils.get_num_parameters(spatial_classifier),
        key_metric="f1_class_mean_nobg",
        num_workers=cfg.compute.metrics_workers,
    )

    criterion = get_criterion(cfg, model, data_info)
    lightning_module = HiddenTwoStreamLightning(model, cfg, datasets, metrics, criterion)
    # Avoid DeepEthogram test-end plotting crash when the eval H5 has only test metrics.
    lightning_module.visualization_func = lambda *args, **kwargs: None
    stopper = get_stopper(cfg)
    trainer = get_trainer_from_cfg(cfg, lightning_module, stopper)
    robust_state = install_robust_getitem(3, 3.0)  # survive transient G:\ read stalls
    try:
        trainer.test(model=lightning_module, verbose=False)
    finally:
        restore_robust_getitem(robust_state)

    with h5py.File(metrics_h5, "r") as f:
        test = f["test"]
        summary = {
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint),
            "metrics_h5": str(metrics_h5),
            "split_file_used": str(filtered_split_file),
            "test_videos_kept": int(kept_test_videos),
            "test_videos_dropped_unreadable": int(dropped_test_videos),
            "test_batches": float(test_batches),
            "n_test_samples_dataset": int(len(datasets["test"])),
            "accuracy_overall": float(np.asarray(test["accuracy_overall"][()])[-1]),
            "f1_class_mean": float(np.asarray(test["f1_class_mean"][()])[-1]),
            "f1_class_mean_nobg": float(np.asarray(test["f1_class_mean_nobg"][()])[-1]),
            "loss": float(np.asarray(test["loss"][()])[-1]),
        }

        if "f1_by_class" in test:
            f1_by_class = np.asarray(test["f1_by_class"][()])[-1]
            summary["f1_by_class_last"] = {
                str(name): float(val) for name, val in zip(cfg.project.class_names, f1_by_class)
            }

    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved: {summary_json}")

    # Honest, non-oracle metric report: F1/precision/recall at fixed-0.5 and
    # val-derived thresholds, plus threshold-free mAP/AUROC. Reads the per-threshold
    # curves this eval just wrote, and the val thresholds from the training run h5.
    try:
        val_h5 = run_dir / "classification_metrics.h5"
        report = build_report(
            test_h5=metrics_h5,
            val_h5=val_h5 if val_h5.is_file() else None,
            class_names=list(cfg.project.class_names),
        )
        _print_report(report)
        write_outputs(report, out_dir)
    except Exception as exc:  # never let reporting break the eval
        print(f"[!] honest metric report skipped: {exc}")

    return summary_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate feature extractor checkpoint on final test split")
    parser.add_argument("--run-dir", required=True, help="Training run directory with config.yaml")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path to evaluate")
    parser.add_argument(
        "--test-batches",
        type=float,
        default=50,
        help="Lightning limit_test_batches value. Use 1.0 for full test set.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader workers for the test pass. 0 = crash-proof but slow; 4 is much faster.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_checkpoint(
        run_dir=Path(args.run_dir),
        checkpoint=Path(args.checkpoint),
        test_batches=float(args.test_batches),
        num_workers=int(args.num_workers),
    )
