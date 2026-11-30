import argparse
import glob
import os
import random
import time
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import yaml

import deepethogram.feature_extractor.train as deg_fe_train
import deepethogram.data.utils as deg_data_utils
from deepethogram import projects
from deepethogram.configuration import make_config
from deepethogram.feature_extractor.train import feature_extractor_train

from training_utils import (
    apply_coherent_augmentations,
    apply_training_recipe,
    export_metrics_h5_to_csv,
)


class SafeValEarlyStopping:
    """Validation-metric early stopper without debugger breakpoints."""

    def __init__(
        self,
        patience: int = 10,
        mode: str = "max",
        min_delta: float = 1e-4,
        start_epoch: int = 0,
        num_epochs: int = 1000,
        early_stopping_begins: int = 0,
    ):
        self.name = "early"
        self.patience = int(max(1, patience))
        self.mode = (mode or "max").lower()
        if self.mode not in {"max", "min"}:
            raise ValueError(f"Invalid early stop mode: {mode}")
        self.min_delta = float(max(0.0, min_delta))
        self.epoch_counter = int(start_epoch)
        self.num_epochs = int(num_epochs)
        self.early_stopping_begins = int(max(0, early_stopping_begins))
        self.best_score = None
        self.counter = 0

    def _is_improvement(self, score: float) -> bool:
        if self.best_score is None:
            return True
        if self.mode == "max":
            return score > (self.best_score + self.min_delta)
        return score < (self.best_score - self.min_delta)

    def step(self, score):
        self.epoch_counter += 1

        if score is None or not np.isfinite(score):
            return False, True

        if self.epoch_counter < self.early_stopping_begins:
            if self.best_score is None or self._is_improvement(score):
                self.best_score = float(score)
            return False, False

        if self.epoch_counter == self.early_stopping_begins:
            self.best_score = float(score)
            self.counter = 0
            return True, False

        if self._is_improvement(score):
            self.best_score = float(score)
            self.counter = 0
            best = True
        else:
            self.counter += 1
            best = False

        should_stop = False
        if self.epoch_counter >= self.num_epochs:
            should_stop = True
        if self.counter >= self.patience:
            should_stop = True

        return best, should_stop

    def __call__(self, score):
        return self.step(score)


def install_safe_early_stopper(mode: str, min_delta: float):
    original_get_stopper = deg_fe_train.get_stopper

    def _patched_get_stopper(cfg):
        stopping_type = str(cfg.train.stopping_type)
        if stopping_type != "early":
            return original_get_stopper(cfg)
        return SafeValEarlyStopping(
            patience=int(cfg.train.patience),
            mode=mode,
            min_delta=min_delta,
            start_epoch=0,
            num_epochs=int(cfg.train.num_epochs),
            early_stopping_begins=int(cfg.train.early_stopping_begins),
        )

    deg_fe_train.get_stopper = _patched_get_stopper
    return original_get_stopper


def install_random_init_patch(enable: bool):
    if not enable:
        return None

    original_get_cnn = deg_fe_train.get_cnn

    def _patched_get_cnn(*args, **kwargs):
        kwargs["reload_imagenet"] = False
        return original_get_cnn(*args, **kwargs)

    deg_fe_train.get_cnn = _patched_get_cnn
    return original_get_cnn


def install_robust_getitem(max_retries: int = 3, retry_sleep: float = 3.0):
    """Make video-frame loading resilient to transient I/O stalls.

    A single momentary filesystem hiccup on the data drive (a read that stalls, a file that
    briefly reports "not found", antivirus locking a file) makes DeepEthogram's dataset raise
    and kills the whole multi-hour run. Here VideoReader even asserts os.path.isdir when
    os.path.isfile transiently returns False. We wrap SingleVideoDataset.__getitem__ to retry
    the same index a few times (with a short wait), then fall back to a different random valid
    index so one hiccup never aborts training. Returns (cls, original) to restore.
    """
    if max_retries is None or max_retries <= 0:
        return None
    import deepethogram.data.datasets as deg_datasets

    cls = deg_datasets.SingleVideoDataset
    original_getitem = cls.__getitem__

    def _robust_getitem(self, index):
        last_exc = None
        for _ in range(int(max_retries)):
            try:
                return original_getitem(self, index)
            except Exception as exc:  # transient I/O: wait and retry the same sample
                last_exc = exc
                time.sleep(float(retry_sleep))
        # persistent failure for this index: fall back to other random samples
        for _ in range(8):
            try:
                return original_getitem(self, random.randrange(len(self)))
            except Exception:
                continue
        raise last_exc

    cls.__getitem__ = _robust_getitem
    print(f"[i] robust video read active: retry {max_retries}x (sleep {retry_sleep:g}s) then fall back")
    return (cls, original_getitem)


def restore_robust_getitem(state):
    if not state:
        return
    cls, original_getitem = state
    cls.__getitem__ = original_getitem


def install_pos_weight_cap(cap: Optional[float]):
    """Clip the per-class positive loss weight to ``cap``.

    DeepEthogram sets pos_weight = (num_neg/num_pos) ** loss_weight_exp, which for
    ultra-rare classes explodes (e.g. Kicking ~130x vs Onnest). A single batch that
    contains one rare frame then dominates the gradient, destabilising training and
    pushing the model to trade calibration for a few rare-positive hits. Capping the
    weight keeps rare-class sensitivity high without letting one class hijack the loss;
    compensate for the cap by raising oversampling_exp instead.

    ``make_loss_weight`` is imported by *name* into datasets.py and dataloaders.py, so we
    must rebind it in those namespaces (patching data.utils alone would have no effect).
    Returns the objects needed to restore the originals.
    """
    if cap is None or cap <= 0:
        return None

    original = deg_data_utils.make_loss_weight

    def _capped_make_loss_weight(*args, **kwargs):
        pos_weight, softmax_weight = original(*args, **kwargs)
        pos_weight = np.minimum(pos_weight, float(cap)).astype(pos_weight.dtype)
        return pos_weight, softmax_weight

    # Rebind in every module that imported make_loss_weight by name. datasets.py is the
    # feature-extractor path (required); dataloaders.py may fail to import in some envs, so
    # patch it only if it is importable. Returns (module, attr, original) tuples to restore.
    patched = []
    import deepethogram.data.datasets as deg_datasets
    deg_datasets.make_loss_weight = _capped_make_loss_weight
    patched.append((deg_datasets, "make_loss_weight", original))
    try:
        import deepethogram.data.dataloaders as deg_dataloaders
        deg_dataloaders.make_loss_weight = _capped_make_loss_weight
        patched.append((deg_dataloaders, "make_loss_weight", original))
    except Exception:
        pass
    print(f"[i] pos_weight cap active: clipping per-class positive weight to {cap:g}")
    return patched


def restore_pos_weight_cap(patched):
    if not patched:
        return
    for module, attr, original in patched:
        setattr(module, attr, original)


def install_strict_split_patch(enable: bool):
    """Prevent DeepEthogram from auto-assigning missing records to splits."""
    original_update_split = deg_data_utils.update_split
    if not enable:
        return original_update_split

    def _patched_update_split(records: dict, split_dictionary: dict) -> dict:
        return split_dictionary

    deg_data_utils.update_split = _patched_update_split
    return original_update_split


def list_feature_run_dirs(models_dir: str) -> List[str]:
    if not os.path.isdir(models_dir):
        return []
    return sorted(
        [
            d
            for d in os.listdir(models_dir)
            if os.path.isdir(os.path.join(models_dir, d)) and "feature_extractor_train" in d
        ]
    )


def find_latest_model_dir(models_dir: str) -> Optional[str]:
    dirs = list_feature_run_dirs(models_dir)
    if not dirs:
        return None
    return os.path.join(models_dir, dirs[-1])


def choose_new_or_latest_run(models_dir: str, before_dirs: List[str]) -> Optional[str]:
    after_dirs = list_feature_run_dirs(models_dir)
    new_dirs = sorted(set(after_dirs) - set(before_dirs))
    if new_dirs:
        return os.path.join(models_dir, new_dirs[-1])
    if after_dirs:
        return os.path.join(models_dir, after_dirs[-1])
    return None


def find_best_ckpt_by_val_metric(model_dir: str, metric_name: str = "f1_class_mean_nobg") -> Optional[str]:
    metrics_h5 = os.path.join(model_dir, "classification_metrics.h5")
    ckpt_dir = os.path.join(model_dir, "lightning_checkpoints")
    if not (os.path.isfile(metrics_h5) and os.path.isdir(ckpt_dir)):
        return None

    best_epoch = None
    with h5py.File(metrics_h5, "r") as f:
        if "val" not in f or metric_name not in f["val"]:
            return None
        arr = np.asarray(f["val"][metric_name], dtype=float)
        if arr.size == 0:
            return None
        best_epoch = int(np.nanargmax(arr))

    candidates = sorted(glob.glob(os.path.join(ckpt_dir, f"epoch={best_epoch}-*.ckpt")))
    if candidates:
        return candidates[0]

    epoch_ckpts = sorted(glob.glob(os.path.join(ckpt_dir, "epoch=*.ckpt")))
    if epoch_ckpts:
        return epoch_ckpts[-1]

    last_ckpt = os.path.join(ckpt_dir, "last.ckpt")
    if os.path.isfile(last_ckpt):
        return last_ckpt

    return None


def load_split_file(split_file: str) -> Dict:
    with open(split_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Split yaml invalido: {split_file}")
    for key in ["train", "val", "test"]:
        if key not in data or not isinstance(data[key], list):
            raise ValueError(f"Split yaml sin lista {key}: {split_file}")
    return data


def get_labeled_records(data_path: str) -> Dict:
    records = projects.get_records_from_datadir(data_path)
    records = projects.filter_records_for_filetypes(records, ["rgb", "label"])
    return records


def parse_rare_classes(raw: Optional[str]) -> List[str]:
    if raw is None:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def compute_train_video_class_counts(
    records: Dict,
    train_keys: List[str],
    class_names: List[str],
) -> Dict[str, np.ndarray]:
    counts = {}
    for key in train_keys:
        rec = records.get(key)
        if rec is None or "label" not in rec:
            continue
        label_path = rec["label"]
        if not os.path.isfile(label_path):
            continue

        try:
            df = pd.read_csv(label_path, index_col=0)
        except Exception:
            continue

        per_class = np.zeros(len(class_names), dtype=np.int64)
        for i, cname in enumerate(class_names):
            if cname not in df.columns:
                continue
            col = pd.to_numeric(df[cname], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            per_class[i] = int(np.sum(col > 0))
        counts[key] = per_class

    return counts


def infer_rare_classes(
    per_video_counts: Dict[str, np.ndarray],
    class_names: List[str],
    rare_k: int,
    explicit_rare_classes: List[str],
) -> List[str]:
    if explicit_rare_classes:
        return [c for c in explicit_rare_classes if c in class_names and c != "background"]

    total = np.zeros(len(class_names), dtype=np.int64)
    for arr in per_video_counts.values():
        total += arr

    non_bg = [(class_names[i], int(total[i])) for i in range(1, len(class_names))]
    non_bg.sort(key=lambda x: x[1])
    rare = [name for name, _ in non_bg[: max(1, rare_k)]]
    return rare


def build_phase_a_balanced_split(
    base_split_file: str,
    output_split_file: str,
    records: Dict,
    class_names: List[str],
    rare_classes: List[str],
    nonrare_ratio: float,
    min_train_videos: int,
    seed: int,
) -> Dict:
    base = load_split_file(base_split_file)
    base_meta = base.get("metadata", {}) if isinstance(base.get("metadata", {}), dict) else {}
    split_probs = base_meta.get("split", [0.75, 0.15, 0.10])
    if not isinstance(split_probs, list) or len(split_probs) != 3:
        split_probs = [0.75, 0.15, 0.10]

    train_keys = [k for k in base["train"] if k in records]

    per_video_counts = compute_train_video_class_counts(records, train_keys, class_names)
    rare_idx = [class_names.index(c) for c in rare_classes]

    rare_videos = []
    common_videos = []
    for key in train_keys:
        arr = per_video_counts.get(key)
        if arr is None:
            continue
        rare_pos = int(np.sum(arr[rare_idx])) if rare_idx else 0
        if rare_pos > 0:
            rare_videos.append(key)
        else:
            common_videos.append(key)

    rng = random.Random(seed)
    rng.shuffle(common_videos)

    extra_n = int(round(len(rare_videos) * max(0.0, nonrare_ratio)))
    extra_n = min(extra_n, len(common_videos))

    selected = list(rare_videos) + common_videos[:extra_n]

    if len(selected) < min_train_videos:
        need = min(min_train_videos - len(selected), len(common_videos) - extra_n)
        if need > 0:
            selected.extend(common_videos[extra_n : extra_n + need])

    if not selected:
        raise ValueError("No hay videos seleccionados para phase A. Revisa split/labels.")

    split_a = {
        "metadata": {
            "split": split_probs,
            "source_split": base_split_file,
            "phase": "A_balanced_warmup",
            "rare_classes": rare_classes,
            "nonrare_ratio": float(nonrare_ratio),
            "min_train_videos": int(min_train_videos),
            "seed": int(seed),
        },
        "train": sorted(selected),
        "val": list(base["val"]),
        "test": list(base["test"]),
    }

    with open(output_split_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(split_a, f, sort_keys=False)

    return {
        "train_total_base": len(base["train"]),
        "train_total_selected": len(split_a["train"]),
        "train_rare_videos": len(rare_videos),
        "train_common_videos": len(common_videos),
        "rare_classes": rare_classes,
    }


def make_training_cfg(
    project_path: str,
    split_file: str,
    preset: str,
    flow_weights: str,
    feature_weights: Optional[str],
    random_init: bool,
    scheduler: str,
    stopping_type: str,
    lr: float,
    min_lr: float,
    plateau_patience: int,
    plateau_reduction_factor: float,
    num_epochs: int,
    steps_train: int,
    steps_val: int,
    loss_weight_exp: float,
    oversampling_exp: float,
    loss_gamma: float,
    label_smoothing: float,
    early_stopping_begins: int,
    num_workers: Optional[int] = None,
):
    cfg = make_config(
        project_path=project_path,
        config_list=[
            "config",
            "augs",
            "model/feature_extractor",
            "model/flow_generator",
            "train",
            "postprocessor",
            "inference",
        ],
        run_type="train",
        model="feature_extractor",
        use_command_line=False,
        preset=preset,
    )

    cfg.split.train_val_test = [0.75, 0.15, 0.10]
    cfg.split.reload = True
    cfg.validSplitsOnly = True
    cfg.own_split = True
    cfg.split.file = split_file

    cfg.flow_generator.weights = flow_weights
    cfg.feature_extractor.weights = None if random_init else feature_weights

    # On Windows the DataLoader uses process spawn; each worker duplicates memory and can
    # exhaust the page file (WinError 1455). num_workers=0 loads data in the main process,
    # which is the robust choice on low-virtual-memory machines.
    if num_workers is not None:
        cfg.compute.num_workers = int(num_workers)

    apply_coherent_augmentations(cfg)
    apply_training_recipe(
        cfg,
        scheduler=scheduler,
        lr=lr,
        num_epochs=num_epochs,
        steps_train=steps_train,
        steps_val=steps_val,
        loss_weight_exp=loss_weight_exp,
        oversampling_exp=oversampling_exp,
        min_lr=min_lr,
        patience=plateau_patience,
        reduction_factor=plateau_reduction_factor,
        stopping_type=stopping_type,
        early_stopping_begins=early_stopping_begins,
        loss_gamma=loss_gamma,
        label_smoothing=label_smoothing,
    )
    return cfg


def run_training_phase(
    phase_name: str,
    project_path: str,
    cfg,
    random_init: bool,
    early_stop_mode: str,
    early_stop_min_delta: float,
    strict_split: bool,
    loss_weight_max: Optional[float] = None,
    io_retries: int = 3,
    io_retry_sleep: float = 3.0,
) -> Tuple[Optional[str], Optional[str]]:
    models_dir = os.path.join(project_path, "models")
    before = list_feature_run_dirs(models_dir)

    original_get_stopper = install_safe_early_stopper(early_stop_mode, early_stop_min_delta)
    original_get_cnn = install_random_init_patch(random_init)
    original_update_split = install_strict_split_patch(strict_split)
    original_make_loss_weight = install_pos_weight_cap(loss_weight_max)
    robust_getitem_state = install_robust_getitem(io_retries, io_retry_sleep)

    print(f"\n[***] Starting {phase_name} training ...")
    try:
        feature_extractor_train(cfg)
    finally:
        deg_fe_train.get_stopper = original_get_stopper
        if original_get_cnn is not None:
            deg_fe_train.get_cnn = original_get_cnn
        deg_data_utils.update_split = original_update_split
        restore_pos_weight_cap(original_make_loss_weight)
        restore_robust_getitem(robust_getitem_state)

    model_dir = choose_new_or_latest_run(models_dir, before)
    if model_dir is None:
        print(f"[!] {phase_name}: could not locate run directory.")
        return None, None

    metrics_h5 = os.path.join(model_dir, "classification_metrics.h5")
    wide_csv, long_csv = export_metrics_h5_to_csv(metrics_h5, cfg.project.class_names)
    if wide_csv and long_csv:
        print(f"[+] {phase_name}: CSV metrics exported: {wide_csv}")
        print(f"[+] {phase_name}: CSV long metrics exported: {long_csv}")

    best_ckpt = find_best_ckpt_by_val_metric(model_dir, metric_name="f1_class_mean_nobg")
    if best_ckpt:
        print(f"[+] {phase_name}: best checkpoint by val f1_nobg: {best_ckpt}")
    else:
        print(f"[!] {phase_name}: best checkpoint not found.")

    return model_dir, best_ckpt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Two-phase FE training: balanced warm-up + full-split fine-tuning")

    parser.add_argument(
        "--project-path",
        default=r"G:\LBN\Maternal_auto_classification_train_deepethogram",
        help="DeepEthogram project path",
    )
    parser.add_argument(
        "--split-file",
        default=None,
        help="Full split yaml (default: project_path/SPLITS/split_7.yaml)",
    )
    parser.add_argument(
        "--phase-a-split-file",
        default=None,
        help="Output split yaml for phase A balanced warm-up",
    )
    parser.add_argument("--preset", default="deg_m")
    parser.add_argument(
        "--flow-weights",
        default=None,
        help="Flow generator checkpoint path",
    )

    parser.add_argument("--rare-classes", default=None, help="Comma-separated rare classes for phase A")
    parser.add_argument("--rare-k", type=int, default=5, help="If rare-classes not set, infer K rarest classes")
    parser.add_argument("--phase-a-nonrare-ratio", type=float, default=0.75)
    parser.add_argument("--phase-a-min-train-videos", type=int, default=140)
    parser.add_argument("--seed", type=int, default=1337)

    parser.add_argument("--early-stop-mode", choices=["max", "min"], default="max")
    parser.add_argument("--early-stop-min-delta", type=float, default=3e-4)
    parser.set_defaults(strict_split=True)
    parser.add_argument(
        "--strict-split",
        dest="strict_split",
        action="store_true",
        help="Freeze split YAML exactly as provided (no automatic update_split reassignment).",
    )
    parser.add_argument(
        "--allow-split-update",
        dest="strict_split",
        action="store_false",
        help="Allow DeepEthogram to auto-assign missing records to train/val/test.",
    )

    # Phase A defaults (push recall on rare classes)
    # NOTE: default is now ImageNet-pretrained backbone. Training resnet50 from scratch
    # (random init) on ~550 single-cohort videos produced fragile, rig-overfit features
    # that generalised poorly to out-of-distribution videos (the main real-inference
    # failure). Use --phase-a-random-init only for controlled from-scratch experiments.
    parser.set_defaults(phase_a_random_init=False)
    parser.add_argument("--phase-a-random-init", dest="phase_a_random_init", action="store_true",
                        help="Train the Phase A backbone from scratch (no ImageNet). Hurts OOD generalisation.")
    parser.add_argument("--no-phase-a-random-init", dest="phase_a_random_init", action="store_false",
                        help="Use ImageNet-pretrained backbone in Phase A (default, recommended).")
    parser.add_argument("--phase-a-scheduler", default="plateau")
    parser.add_argument("--phase-a-stopping-type", choices=["learning_rate", "early", "num_epochs"], default="early")
    parser.add_argument("--phase-a-lr", type=float, default=8e-6)
    parser.add_argument("--phase-a-min-lr", type=float, default=1e-7)
    parser.add_argument("--phase-a-plateau-patience", type=int, default=8)
    parser.add_argument("--phase-a-plateau-reduction-factor", type=float, default=0.5)
    parser.add_argument("--phase-a-early-stopping-begins", type=int, default=20)
    parser.add_argument("--phase-a-num-epochs", type=int, default=140)
    parser.add_argument("--phase-a-steps-train", type=int, default=800)
    parser.add_argument("--phase-a-steps-val", type=int, default=240)
    parser.add_argument("--phase-a-loss-weight-exp", type=float, default=0.75)
    parser.add_argument("--phase-a-oversampling-exp", type=float, default=0.35)
    parser.add_argument("--phase-a-loss-gamma", type=float, default=1.5)
    parser.add_argument("--phase-a-label-smoothing", type=float, default=0.05)

    # Phase B defaults (fine-tune on real distribution WITHOUT de-weighting rare classes).
    # Previously Phase B lowered loss_weight_exp/oversampling below Phase A ("recalibration"),
    # which dragged the decision boundary back toward the majority classes and undid Phase A's
    # rare-class sensitivity -- the model then minimised aggregate frame error instead of
    # learning the rare behaviours. Phase B now keeps weighting >= Phase A (enforced at runtime).
    parser.add_argument("--phase-b-scheduler", default="plateau")
    parser.add_argument("--phase-b-stopping-type", choices=["learning_rate", "early", "num_epochs"], default="early")
    parser.add_argument("--phase-b-lr", type=float, default=4e-6)
    parser.add_argument("--phase-b-min-lr", type=float, default=1e-7)
    parser.add_argument("--phase-b-plateau-patience", type=int, default=10)
    parser.add_argument("--phase-b-plateau-reduction-factor", type=float, default=0.5)
    parser.add_argument("--phase-b-early-stopping-begins", type=int, default=20)
    parser.add_argument("--phase-b-num-epochs", type=int, default=180)
    parser.add_argument("--phase-b-steps-train", type=int, default=600)
    parser.add_argument("--phase-b-steps-val", type=int, default=240)
    parser.add_argument("--phase-b-loss-weight-exp", type=float, default=0.75)
    parser.add_argument("--phase-b-oversampling-exp", type=float, default=0.35)
    parser.add_argument("--phase-b-loss-gamma", type=float, default=1.5)
    parser.add_argument("--phase-b-label-smoothing", type=float, default=0.05)
    parser.add_argument("--phase-b-initial-weights", default=None, help="Optional override checkpoint for phase B")

    # Cap the per-class positive loss weight (see install_pos_weight_cap). <=0 disables.
    parser.add_argument("--loss-weight-max", type=float, default=15.0,
                        help="Clip per-class pos_weight to this value in both phases (0 or negative = no cap).")

    # DataLoader workers. On Windows with a small page file, use 0 to avoid WinError 1455.
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Override cfg.compute.num_workers for both phases. Use 0 on low-memory Windows.")

    # Resilience to transient data-drive I/O stalls (see install_robust_getitem).
    parser.add_argument("--io-retries", type=int, default=3,
                        help="Retries on a failed frame read before falling back to another sample (0 disables).")
    parser.add_argument("--io-retry-sleep", type=float, default=3.0,
                        help="Seconds to wait between I/O read retries.")

    # Resume support: skip Phase A and go straight to Phase B from an existing checkpoint.
    parser.add_argument("--skip-phase-a", action="store_true",
                        help="Do not run Phase A. Requires --phase-b-initial-weights or --phase-a-run-dir.")
    parser.add_argument("--phase-a-run-dir", default=None,
                        help="Existing Phase A run dir; its best val checkpoint is used as Phase B init when --skip-phase-a.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_path = os.path.abspath(args.project_path)
    split_file = args.split_file or os.path.join(project_path, "SPLITS", "split_7.yaml")
    phase_a_split_file = args.phase_a_split_file or os.path.join(project_path, "SPLITS", "split_7_phaseA_balanced.yaml")

    # DeepEthogram chdir's into the run directory during setup, so any relative path passed
    # on the command line (e.g. SPLITS\split_7.yaml) would stop resolving. Force absolute.
    split_file = os.path.abspath(split_file)
    phase_a_split_file = os.path.abspath(phase_a_split_file)
    if args.phase_a_run_dir:
        args.phase_a_run_dir = os.path.abspath(args.phase_a_run_dir)
    if args.phase_b_initial_weights:
        args.phase_b_initial_weights = os.path.abspath(args.phase_b_initial_weights)

    if not os.path.isfile(split_file):
        raise FileNotFoundError(f"Split file not found: {split_file}")

    default_flow = os.path.join(
        project_path,
        "models",
        "260401_184909_flow_generator_train",
        "lightning_checkpoints",
        "last.ckpt",
    )
    flow_weights = os.path.abspath(args.flow_weights or default_flow)
    if not os.path.isfile(flow_weights):
        raise FileNotFoundError(f"Flow weights not found: {flow_weights}")

    base_cfg = make_config(
        project_path=project_path,
        config_list=["config"],
        run_type="train",
        model="feature_extractor",
        use_command_line=False,
        preset=args.preset,
    )

    if args.skip_phase_a:
        # Resume path: Phase A already produced a (converged) checkpoint; go straight to B.
        phase_a_dir = args.phase_a_run_dir
        phase_a_best_ckpt = None
        if args.phase_a_run_dir:
            phase_a_best_ckpt = find_best_ckpt_by_val_metric(
                args.phase_a_run_dir, metric_name="f1_class_mean_nobg"
            )
        print("\n[i] Skipping Phase A (--skip-phase-a).")
        print(f"    Phase A run dir: {phase_a_dir}")
        print(f"    Phase A best ckpt: {phase_a_best_ckpt}")
    else:
        class_names = list(base_cfg.project.class_names)
        records = get_labeled_records(base_cfg.project.data_path)
        base_split = load_split_file(split_file)
        per_video_counts = compute_train_video_class_counts(records, base_split["train"], class_names)

        rare_classes = infer_rare_classes(
            per_video_counts,
            class_names,
            rare_k=args.rare_k,
            explicit_rare_classes=parse_rare_classes(args.rare_classes),
        )
        if not rare_classes:
            raise ValueError("Could not infer rare classes. Check labels/split.")

        summary = build_phase_a_balanced_split(
            base_split_file=split_file,
            output_split_file=phase_a_split_file,
            records=records,
            class_names=class_names,
            rare_classes=rare_classes,
            nonrare_ratio=args.phase_a_nonrare_ratio,
            min_train_videos=args.phase_a_min_train_videos,
            seed=args.seed,
        )

        print("\n[i] Phase A split created:")
        print(f"    file: {phase_a_split_file}")
        print(f"    rare classes: {summary['rare_classes']}")
        print(f"    train selected: {summary['train_total_selected']} / {summary['train_total_base']}")
        print(f"    train rare videos: {summary['train_rare_videos']}")

        cfg_a = make_training_cfg(
            project_path=project_path,
            split_file=phase_a_split_file,
            preset=args.preset,
            flow_weights=flow_weights,
            feature_weights=None,
            random_init=bool(args.phase_a_random_init),
            scheduler=args.phase_a_scheduler,
            stopping_type=args.phase_a_stopping_type,
            lr=args.phase_a_lr,
            min_lr=args.phase_a_min_lr,
            plateau_patience=args.phase_a_plateau_patience,
            plateau_reduction_factor=args.phase_a_plateau_reduction_factor,
            num_epochs=args.phase_a_num_epochs,
            steps_train=args.phase_a_steps_train,
            steps_val=args.phase_a_steps_val,
            loss_weight_exp=args.phase_a_loss_weight_exp,
            oversampling_exp=args.phase_a_oversampling_exp,
            loss_gamma=args.phase_a_loss_gamma,
            label_smoothing=args.phase_a_label_smoothing,
            early_stopping_begins=args.phase_a_early_stopping_begins,
            num_workers=args.num_workers,
        )

        phase_a_dir, phase_a_best_ckpt = run_training_phase(
            phase_name="Phase A",
            project_path=project_path,
            cfg=cfg_a,
            random_init=bool(args.phase_a_random_init),
            early_stop_mode=args.early_stop_mode,
            early_stop_min_delta=args.early_stop_min_delta,
            strict_split=bool(args.strict_split),
            loss_weight_max=args.loss_weight_max,
            io_retries=args.io_retries,
            io_retry_sleep=args.io_retry_sleep,
        )

    # Never let Phase B de-weight rare classes below Phase A: that "recalibration" toward
    # the natural distribution is exactly what made the model predict by frequency.
    if args.phase_b_loss_weight_exp < args.phase_a_loss_weight_exp:
        print(f"[!] phase-b-loss-weight-exp ({args.phase_b_loss_weight_exp}) < phase A "
              f"({args.phase_a_loss_weight_exp}); clamping up to Phase A value.")
        args.phase_b_loss_weight_exp = args.phase_a_loss_weight_exp
    if args.phase_b_oversampling_exp < args.phase_a_oversampling_exp:
        print(f"[!] phase-b-oversampling-exp ({args.phase_b_oversampling_exp}) < phase A "
              f"({args.phase_a_oversampling_exp}); clamping up to Phase A value.")
        args.phase_b_oversampling_exp = args.phase_a_oversampling_exp

    if args.phase_b_initial_weights:
        phase_b_weights = args.phase_b_initial_weights
    else:
        phase_b_weights = phase_a_best_ckpt

    if not phase_b_weights or not os.path.isfile(phase_b_weights):
        raise FileNotFoundError(
            "No valid phase-B initial weights. Provide --phase-b-initial-weights or ensure phase A produced ckpt."
        )

    cfg_b = make_training_cfg(
        project_path=project_path,
        split_file=split_file,
        preset=args.preset,
        flow_weights=flow_weights,
        feature_weights=phase_b_weights,
        random_init=False,
        scheduler=args.phase_b_scheduler,
        stopping_type=args.phase_b_stopping_type,
        lr=args.phase_b_lr,
        min_lr=args.phase_b_min_lr,
        plateau_patience=args.phase_b_plateau_patience,
        plateau_reduction_factor=args.phase_b_plateau_reduction_factor,
        num_epochs=args.phase_b_num_epochs,
        steps_train=args.phase_b_steps_train,
        steps_val=args.phase_b_steps_val,
        loss_weight_exp=args.phase_b_loss_weight_exp,
        oversampling_exp=args.phase_b_oversampling_exp,
        loss_gamma=args.phase_b_loss_gamma,
        label_smoothing=args.phase_b_label_smoothing,
        early_stopping_begins=args.phase_b_early_stopping_begins,
        num_workers=args.num_workers,
    )

    phase_b_dir, phase_b_best_ckpt = run_training_phase(
        phase_name="Phase B",
        project_path=project_path,
        cfg=cfg_b,
        random_init=False,
        early_stop_mode=args.early_stop_mode,
        early_stop_min_delta=args.early_stop_min_delta,
        strict_split=bool(args.strict_split),
        loss_weight_max=args.loss_weight_max,
        io_retries=args.io_retries,
        io_retry_sleep=args.io_retry_sleep,
    )

    print("\n[✓] Two-phase training finished")
    print(f"    Phase A dir: {phase_a_dir}")
    print(f"    Phase A best ckpt: {phase_a_best_ckpt}")
    print(f"    Phase B dir: {phase_b_dir}")
    print(f"    Phase B best ckpt: {phase_b_best_ckpt}")


if __name__ == "__main__":
    main()
