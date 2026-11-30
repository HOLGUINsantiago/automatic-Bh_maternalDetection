import os
from typing import Iterable

import h5py
import pandas as pd


def apply_coherent_augmentations(cfg):
    """Apply conservative, behavior-preserving augmentations.

    These settings avoid unrealistic image transforms while still improving robustness.
    """
    cfg.augs.LR = 0.5
    cfg.augs.UD = 0.0
    cfg.augs.degrees = 5
    cfg.augs.brightness = 0.12
    cfg.augs.contrast = 0.12
    cfg.augs.hue = 0.0
    cfg.augs.saturation = 0.0
    cfg.augs.grayscale = 0.0
    cfg.augs.random_resize = False


def apply_training_recipe(
    cfg,
    scheduler: str = 'plateau',
    lr: float = 1e-4,
    num_epochs: int = 180,
    steps_train: int = 300,
    steps_val: int = 300,
    loss_weight_exp: float = 1.5,
    oversampling_exp: float = 0.2,
    min_lr: float = 1e-7,
    patience: int = 10,
    reduction_factor: float = 0.5,
    stopping_type: str = 'learning_rate',
    early_stopping_begins: int = 20,
    loss_gamma: float = None,
    label_smoothing: float = None,
):
    """Apply a training recipe focused on imbalanced behavior datasets."""
    scheduler = (scheduler or 'plateau').lower()
    if scheduler == 'cosine':
        # DeepEthogram custom cosine scheduler is rejected by some PL versions.
        print('[!] scheduler=cosine is incompatible with the installed PyTorch Lightning version. Falling back to multistep.')
        scheduler = 'multistep'

    if scheduler not in {'plateau', 'multistep'}:
        print(f'[!] Unknown scheduler {scheduler}. Falling back to plateau.')
        scheduler = 'plateau'

    cfg.train.lr = lr
    cfg.train.scheduler = scheduler
    cfg.train.num_epochs = num_epochs
    cfg.train.loss_weight_exp = loss_weight_exp
    cfg.train.oversampling_exp = oversampling_exp
    cfg.train.stopping_type = stopping_type
    cfg.train.early_stopping_begins = early_stopping_begins
    if loss_gamma is not None:
        cfg.train.loss_gamma = float(loss_gamma)
    if label_smoothing is not None:
        cfg.train.label_smoothing = float(label_smoothing)

    if scheduler == 'multistep' and (not hasattr(cfg.train, 'milestones') or cfg.train.milestones is None):
        cfg.train.milestones = [50, 100, 150]

    if not hasattr(cfg.train, 'steps_per_epoch') or cfg.train.steps_per_epoch is None:
        cfg.train.steps_per_epoch = {}

    cfg.train.steps_per_epoch.train = steps_train
    cfg.train.steps_per_epoch.val = steps_val
    cfg.train.steps_per_epoch.test = min(50, steps_val)

    # Keep the regularization and stopping controls explicit for reproducibility.
    cfg.train.min_lr = min_lr
    if scheduler == 'plateau':
        cfg.train.patience = patience
        cfg.train.reduction_factor = reduction_factor


def _safe_class_names(class_names: Iterable[str], width: int):
    class_names = list(class_names)
    if len(class_names) == width:
        return class_names
    return [f'class_{i}' for i in range(width)]


def export_metrics_h5_to_csv(metrics_h5_path: str, class_names: Iterable[str]):
    """Export DeepEthogram HDF5 metrics to wide and long CSV files.

    Returns a tuple: (wide_csv_path, long_csv_path) or (None, None) if missing input.
    """
    if not os.path.isfile(metrics_h5_path):
        return None, None

    column_data = {}

    with h5py.File(metrics_h5_path, 'r') as f:
        for split in f.keys():
            split_group = f[split]
            for metric_name, metric_obj in split_group.items():
                if not isinstance(metric_obj, h5py.Dataset):
                    continue

                values = metric_obj[()]
                if values.ndim == 1:
                    column_data[f'{split}.{metric_name}'] = values
                    continue

                if values.ndim == 2:
                    cols = _safe_class_names(class_names, values.shape[1])
                    for i, cls_name in enumerate(cols):
                        column_data[f'{split}.{metric_name}.{cls_name}'] = values[:, i]
                    continue

                # Flatten any high-dimensional metric (e.g., confusion matrices) per epoch.
                flat = values.reshape(values.shape[0], -1)
                for j in range(flat.shape[1]):
                    column_data[f'{split}.{metric_name}.flat_{j}'] = flat[:, j]

    if not column_data:
        return None, None

    max_len = max(len(v) for v in column_data.values())
    aligned_data = {'epoch': pd.Series(range(max_len))}
    for col_name, values in column_data.items():
        aligned_data[col_name] = pd.Series(values).reindex(range(max_len))

    wide_df = pd.DataFrame(aligned_data)

    output_dir = os.path.dirname(metrics_h5_path)
    wide_csv_path = os.path.join(output_dir, 'metrics_epoch_wide.csv')
    long_csv_path = os.path.join(output_dir, 'metrics_epoch_long.csv')

    wide_df.to_csv(wide_csv_path, index=False)
    wide_df.melt(id_vars=['epoch'], var_name='metric', value_name='value').to_csv(long_csv_path, index=False)

    return wide_csv_path, long_csv_path
