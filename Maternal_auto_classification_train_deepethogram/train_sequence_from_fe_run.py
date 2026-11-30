import argparse
import glob
import os
from typing import Optional

import numpy as np
import yaml

import deepethogram.data.utils as deg_data_utils
import deepethogram.feature_extractor.train as deg_fe_train
import deepethogram.sequence.train as deg_seq_train
from deepethogram.configuration import make_config
from deepethogram.feature_extractor.inference import feature_extractor_inference

from training_utils import apply_training_recipe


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


def install_strict_split_patch(enable: bool):
    """Prevent DeepEthogram from auto-assigning missing records to splits."""
    original_update_split = deg_data_utils.update_split
    if not enable:
        return original_update_split

    def _patched_update_split(records: dict, split_dictionary: dict) -> dict:
        return split_dictionary

    deg_data_utils.update_split = _patched_update_split
    return original_update_split


def load_yaml(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_run_dirs(models_dir: str, run_tag: str):
    if not os.path.isdir(models_dir):
        return []
    return sorted(
        [
            d
            for d in os.listdir(models_dir)
            if os.path.isdir(os.path.join(models_dir, d)) and run_tag in d
        ]
    )


def choose_new_or_latest_run(models_dir: str, run_tag: str, before_dirs):
    after_dirs = list_run_dirs(models_dir, run_tag)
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

    import h5py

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline: FE inference over all data, then sequence training aligned with a FE run config"
    )
    parser.add_argument(
        "--project-path",
        default=r"G:\LBN\Maternal_auto_classification_train_deepethogram",
        help="DeepEthogram project path",
    )
    parser.add_argument(
        "--fe-run-dir",
        required=True,
        help="Feature extractor run directory containing config.yaml and classification_metrics.h5",
    )
    parser.add_argument(
        "--fe-checkpoint",
        default=None,
        help="Optional FE checkpoint for inference. Default: best by val f1_nobg from --fe-run-dir",
    )
    parser.add_argument("--flow-weights", default=None, help="Optional flow checkpoint override")

    parser.add_argument("--skip-fe-inference", action="store_true", help="Skip FE inference step")
    parser.add_argument(
        "--inference-directories",
        default="all",
        help="Directories to infer: 'all' or one absolute directory path",
    )
    parser.add_argument("--inference-overwrite", action="store_true", help="Overwrite existing outputs during FE inference")
    parser.add_argument("--inference-batch-size", type=int, default=8)
    parser.add_argument("--inference-workers", type=int, default=6)

    parser.add_argument("--sequence-init-weights", default=None, help="Optional sequence checkpoint to warm-start")
    parser.add_argument("--split-file", default=None, help="Split YAML for sequence training")
    parser.add_argument("--strict-split", dest="strict_split", action="store_true")
    parser.add_argument("--allow-split-update", dest="strict_split", action="store_false")
    parser.set_defaults(strict_split=True)

    parser.add_argument("--scheduler", default=None)
    parser.add_argument("--stopping-type", choices=["learning_rate", "early", "num_epochs"], default=None)
    parser.add_argument("--early-stop-mode", choices=["max", "min"], default="max")
    parser.add_argument("--early-stop-min-delta", type=float, default=3e-4)

    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--plateau-patience", type=int, default=None)
    parser.add_argument("--plateau-reduction-factor", type=float, default=None)
    parser.add_argument("--early-stopping-begins", type=int, default=None)

    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--steps-train", type=int, default=None)
    parser.add_argument("--steps-val", type=int, default=None)

    parser.add_argument("--loss-weight-exp", type=float, default=None)
    parser.add_argument("--oversampling-exp", type=float, default=None)
    parser.add_argument("--loss-gamma", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)

    parser.add_argument("--train-batch-size", type=int, default=8)
    parser.add_argument("--train-workers", type=int, default=3)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_path = args.project_path
    fe_run_dir = args.fe_run_dir
    fe_cfg_path = os.path.join(fe_run_dir, "config.yaml")
    if not os.path.isfile(fe_cfg_path):
        raise FileNotFoundError(f"config.yaml not found in FE run dir: {fe_run_dir}")

    fe_cfg_dict = load_yaml(fe_cfg_path)

    fe_ckpt = args.fe_checkpoint or find_best_ckpt_by_val_metric(fe_run_dir, metric_name="f1_class_mean_nobg")
    if not fe_ckpt or not os.path.isfile(fe_ckpt):
        raise FileNotFoundError("Could not resolve a valid FE checkpoint. Pass --fe-checkpoint explicitly.")

    flow_weights = args.flow_weights or fe_cfg_dict["flow_generator"]["weights"]
    if not flow_weights or not os.path.isfile(flow_weights):
        raise FileNotFoundError(f"Flow weights not found: {flow_weights}")

    split_file = args.split_file or fe_cfg_dict["split"]["file"]
    if not split_file or not os.path.isfile(split_file):
        raise FileNotFoundError(f"Split file not found: {split_file}")

    if not args.skip_fe_inference:
        cfg_infer = make_config(
            project_path=project_path,
            config_list=["config", "augs", "model/feature_extractor", "model/flow_generator", "inference", "postprocessor"],
            run_type="inference",
            model="feature_extractor",
            use_command_line=False,
            preset="deg_m",
        )

        cfg_infer.feature_extractor.weights = fe_ckpt
        cfg_infer.flow_generator.weights = flow_weights

        cfg_infer.inference.directory_list = args.inference_directories
        cfg_infer.inference.overwrite = bool(args.inference_overwrite)
        cfg_infer.inference.ignore_error = True

        cfg_infer.postprocessor.min_bout_length = 10
        cfg_infer.postprocessor.min_bout_per_behavior = [5] * len(cfg_infer.project.class_names)

        cfg_infer.compute.batch_size = int(args.inference_batch_size)
        cfg_infer.compute.num_workers = int(args.inference_workers)

        print("[***] Running FE inference for sequence inputs ...")
        print(f"    FE checkpoint: {fe_ckpt}")
        print(f"    Flow checkpoint: {flow_weights}")
        print(f"    directories: {args.inference_directories}")
        print(f"    overwrite: {cfg_infer.inference.overwrite}")
        feature_extractor_inference(cfg_infer)

    cfg_seq = make_config(
        project_path=project_path,
        config_list=["config", "augs", "model/sequence", "model/feature_extractor", "train", "postprocessor", "inference"],
        run_type="train",
        model="sequence",
        use_command_line=False,
        preset="deg_m",
    )

    cfg_seq.split.file = split_file
    cfg_seq.split.reload = True
    cfg_seq.validSplitsOnly = True
    cfg_seq.own_split = True

    cfg_seq.compute.batch_size = int(args.train_batch_size)
    cfg_seq.compute.num_workers = int(args.train_workers)

    cfg_seq.feature_extractor.arch = fe_cfg_dict["feature_extractor"]["arch"]
    if cfg_seq.sequence.latent_name is None:
        cfg_seq.sequence.latent_name = cfg_seq.feature_extractor.arch

    cfg_seq.sequence.weights = args.sequence_init_weights

    fe_train = fe_cfg_dict.get("train", {})
    fe_steps = fe_train.get("steps_per_epoch", {})

    scheduler = args.scheduler or fe_train.get("scheduler", "plateau")
    stopping_type = args.stopping_type or fe_train.get("stopping_type", "early")
    lr = float(args.lr if args.lr is not None else fe_train.get("lr", 3e-6))
    min_lr = float(args.min_lr if args.min_lr is not None else fe_train.get("min_lr", 1e-7))
    plateau_patience = int(args.plateau_patience if args.plateau_patience is not None else fe_train.get("patience", 10))
    plateau_reduction_factor = float(
        args.plateau_reduction_factor if args.plateau_reduction_factor is not None else fe_train.get("reduction_factor", 0.5)
    )
    early_stopping_begins = int(
        args.early_stopping_begins
        if args.early_stopping_begins is not None
        else fe_train.get("early_stopping_begins", 20)
    )

    num_epochs = int(args.num_epochs if args.num_epochs is not None else fe_train.get("num_epochs", 160))
    steps_train = int(args.steps_train if args.steps_train is not None else fe_steps.get("train", 600))
    steps_val = int(args.steps_val if args.steps_val is not None else fe_steps.get("val", 240))

    loss_weight_exp = float(args.loss_weight_exp if args.loss_weight_exp is not None else fe_train.get("loss_weight_exp", 0.45))
    oversampling_exp = float(
        args.oversampling_exp if args.oversampling_exp is not None else fe_train.get("oversampling_exp", 0.08)
    )
    loss_gamma = float(args.loss_gamma if args.loss_gamma is not None else fe_train.get("loss_gamma", 0.5))
    label_smoothing = float(
        args.label_smoothing if args.label_smoothing is not None else fe_train.get("label_smoothing", 0.01)
    )

    apply_training_recipe(
        cfg_seq,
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

    # Sequence training does not have a matching pretrained sequence checkpoint in this pipeline,
    # so L2-SP would fail when DeepEthogram looks up a pretrained file for TGMJ.
    cfg_seq.train.regularization.style = "l2"

    print("\n[***] Starting sequence training ...")
    print(f"    split: {split_file}")
    print(f"    latent_name: {cfg_seq.sequence.latent_name}")
    print(f"    init sequence weights: {cfg_seq.sequence.weights}")
    print(f"    scheduler: {scheduler}")
    print(f"    stopping_type: {stopping_type}")
    print(f"    lr: {lr}")
    print(f"    epochs: {num_epochs}")

    models_dir = os.path.join(project_path, "models")
    before = list_run_dirs(models_dir, "sequence_train")

    original_get_stopper = install_safe_early_stopper(args.early_stop_mode, args.early_stop_min_delta)
    original_seq_get_stopper = deg_seq_train.get_stopper
    original_update_split = install_strict_split_patch(bool(args.strict_split))

    try:
        deg_seq_train.get_stopper = deg_fe_train.get_stopper
        deg_seq_train.sequence_train(cfg_seq)
    finally:
        deg_seq_train.get_stopper = original_seq_get_stopper
        deg_fe_train.get_stopper = original_get_stopper
        deg_data_utils.update_split = original_update_split

    sequence_run_dir = choose_new_or_latest_run(models_dir, "sequence_train", before)
    if sequence_run_dir:
        print(f"[+] Sequence run dir: {sequence_run_dir}")
    else:
        print("[!] Could not resolve sequence run dir after training.")


if __name__ == "__main__":
    main()
