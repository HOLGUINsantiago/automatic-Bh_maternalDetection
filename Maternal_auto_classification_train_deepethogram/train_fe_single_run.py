import argparse
import os
from typing import Optional

import numpy as np

from deepethogram.configuration import make_config
import deepethogram.feature_extractor.train as deg_fe_train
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


def find_latest_model_dir(models_dir: str) -> Optional[str]:
    all_dirs = [
        d
        for d in os.listdir(models_dir)
        if os.path.isdir(os.path.join(models_dir, d)) and "feature_extractor_train" in d
    ]
    if not all_dirs:
        return None
    return os.path.join(models_dir, sorted(all_dirs)[-1])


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-run FE training without complex incremental loop")
    parser.add_argument(
        "--project-path",
        default=r"G:\LBN\Maternal_auto_classification_train_deepethogram",
        help="DeepEthogram project path",
    )
    parser.add_argument(
        "--split-file",
        default=None,
        help="Path to split yaml. Defaults to project_path/SPLITS/split_7.yaml",
    )
    parser.add_argument("--preset", default="deg_m")

    parser.add_argument("--feature-weights", default=None, help="Optional FE checkpoint to warm-start")
    parser.add_argument("--random-init", action="store_true", help="Force random init for FE CNN backbones")
    parser.add_argument(
        "--flow-weights",
        default=None,
        help="Flow generator checkpoint path. Required for HiddenTwoStream.",
    )

    parser.add_argument("--scheduler", default="plateau")
    parser.add_argument("--stopping-type", choices=["learning_rate", "early", "num_epochs"], default="learning_rate")
    parser.add_argument("--early-stop-mode", choices=["max", "min"], default="max")
    parser.add_argument("--early-stop-min-delta", type=float, default=3e-4)
    parser.add_argument("--early-stopping-begins", type=int, default=25)

    parser.add_argument("--lr", type=float, default=6e-6)
    parser.add_argument("--min-lr", type=float, default=1e-7)
    parser.add_argument("--plateau-patience", type=int, default=10)
    parser.add_argument("--plateau-reduction-factor", type=float, default=0.5)

    parser.add_argument("--num-epochs", type=int, default=220)
    parser.add_argument("--steps-train", type=int, default=240)
    parser.add_argument("--steps-val", type=int, default=200)

    parser.add_argument("--loss-weight-exp", type=float, default=0.35)
    parser.add_argument("--oversampling-exp", type=float, default=0.05)
    parser.add_argument("--loss-gamma", type=float, default=1.0)
    parser.add_argument("--label-smoothing", type=float, default=0.01)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_path = args.project_path
    split_file = args.split_file or os.path.join(project_path, "SPLITS", "split_7.yaml")
    if not os.path.isfile(split_file):
        raise FileNotFoundError(f"Split file not found: {split_file}")

    default_flow = os.path.join(
        project_path,
        "models",
        "260401_184909_flow_generator_train",
        "lightning_checkpoints",
        "last.ckpt",
    )
    flow_weights = args.flow_weights or default_flow
    if not os.path.isfile(flow_weights):
        raise FileNotFoundError(f"Flow weights not found: {flow_weights}")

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
        preset=args.preset,
    )

    cfg.split.train_val_test = [0.75, 0.15, 0.10]
    cfg.split.reload = True
    cfg.validSplitsOnly = True
    cfg.own_split = True
    cfg.split.file = split_file

    cfg.flow_generator.weights = flow_weights

    if args.random_init:
        cfg.feature_extractor.weights = None
    else:
        cfg.feature_extractor.weights = args.feature_weights

    apply_coherent_augmentations(cfg)
    apply_training_recipe(
        cfg,
        scheduler=args.scheduler,
        lr=args.lr,
        num_epochs=args.num_epochs,
        steps_train=args.steps_train,
        steps_val=args.steps_val,
        loss_weight_exp=args.loss_weight_exp,
        oversampling_exp=args.oversampling_exp,
        min_lr=args.min_lr,
        patience=args.plateau_patience,
        reduction_factor=args.plateau_reduction_factor,
        stopping_type=args.stopping_type,
        early_stopping_begins=args.early_stopping_begins,
        loss_gamma=args.loss_gamma,
        label_smoothing=args.label_smoothing,
    )

    original_get_stopper = install_safe_early_stopper(args.early_stop_mode, args.early_stop_min_delta)
    original_get_cnn = install_random_init_patch(args.random_init)

    try:
        feature_extractor_train(cfg)
    finally:
        deg_fe_train.get_stopper = original_get_stopper
        if original_get_cnn is not None:
            deg_fe_train.get_cnn = original_get_cnn

    latest_model_dir = find_latest_model_dir(os.path.join(project_path, "models"))
    if latest_model_dir:
        metrics_h5 = os.path.join(latest_model_dir, "classification_metrics.h5")
        wide_csv, long_csv = export_metrics_h5_to_csv(metrics_h5, cfg.project.class_names)
        if wide_csv and long_csv:
            print(f"[+] CSV metricas exportado: {wide_csv}")
            print(f"[+] CSV metricas long exportado: {long_csv}")
        else:
            print("[!] No se pudo exportar metricas a CSV")


if __name__ == "__main__":
    main()
