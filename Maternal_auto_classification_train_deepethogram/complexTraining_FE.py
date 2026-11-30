import os
import re
import yaml
import time
import random
import argparse
from collections import defaultdict
import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
import deepethogram.feature_extractor.train as deg_fe_train
from deepethogram.feature_extractor.losses import BinaryFocalLoss, CrossEntropyLoss, ClassificationLoss
from deepethogram.losses import get_regularization_loss
from deepethogram.feature_extractor.train import feature_extractor_train
from deepethogram.configuration import make_config
from training_utils import apply_coherent_augmentations, apply_training_recipe, export_metrics_h5_to_csv

def parse_record_metadata(record_name):
    upper_name = record_name.upper()
    if 'CONT' in upper_name:
        condition = 'CONT'
    elif 'LBN' in upper_name:
        condition = 'LBN'
    else:
        condition = 'UNK'

    cage_match = re.match(r'^(Cage[^-]+)', record_name, flags=re.IGNORECASE)
    if cage_match:
        cage = cage_match.group(1)
    else:
        # Keep unknown names in distinct groups to avoid accidental leakage.
        cage = f'UNK_{record_name.split("-")[0]}'

    return condition, cage


def get_labeled_records(data_path):
    records = []
    for folder in sorted(os.listdir(data_path)):
        folder_path = os.path.join(data_path, folder)
        if not os.path.isdir(folder_path):
            continue

        has_labels = False
        for file in os.listdir(folder_path):
            if file.endswith('_labels.csv'):
                has_labels = True
                break
        if not has_labels:
            continue

        condition, cage = parse_record_metadata(folder)
        records.append({'name': folder, 'condition': condition, 'cage': cage})

    return records


def get_project_class_names(project_path):
    config_path = os.path.join(project_path, 'project_config.yaml')
    with open(config_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    return cfg['project']['class_names']


def _load_record_positive_counts(data_path, record_name, class_names):
    record_dir = os.path.join(data_path, record_name)
    if not os.path.isdir(record_dir):
        return {cls: 0 for cls in class_names}

    label_files = [f for f in os.listdir(record_dir) if f.endswith('_labels.csv')]
    if not label_files:
        return {cls: 0 for cls in class_names}

    label_file = os.path.join(record_dir, sorted(label_files)[0])
    df = pd.read_csv(label_file, index_col=0)
    for cls in class_names:
        if cls not in df.columns:
            df[cls] = 0

    positives = (df[class_names] == 1).sum(axis=0).astype('int64')
    return {cls: int(positives[cls]) for cls in class_names}


def _build_residual_priority_train_order(data_path, train_pool, class_names, seed=1337):
    if not train_pool:
        return []

    record_counts = {
        record: _load_record_positive_counts(data_path, record, class_names)
        for record in train_pool
    }

    total_counts = {cls: 0 for cls in class_names}
    for counts in record_counts.values():
        for cls in class_names:
            total_counts[cls] += counts.get(cls, 0)

    residual_weights = {}
    for cls in class_names:
        if cls == 'background':
            residual_weights[cls] = 0.0
        else:
            residual_weights[cls] = 1.0 / max(1, total_counts[cls])

    rng = random.Random(seed)
    by_condition = defaultdict(list)
    for record in train_pool:
        counts = record_counts[record]
        score = sum(counts.get(cls, 0) * residual_weights[cls] for cls in class_names)
        tie_break = rng.random()
        cond, _ = parse_record_metadata(record)
        by_condition[cond].append((record, score, tie_break))

    for cond in by_condition:
        by_condition[cond].sort(key=lambda x: (x[1], x[2]), reverse=True)

    proportions = {
        cond: len(entries) / len(train_pool)
        for cond, entries in by_condition.items()
    }
    taken = {cond: 0 for cond in by_condition}

    ordered = []
    while True:
        available = [cond for cond, entries in by_condition.items() if entries]
        if not available:
            break

        step = len(ordered) + 1
        deficits = {}
        for cond in available:
            desired_now = step * proportions[cond]
            deficits[cond] = desired_now - taken[cond]

        chosen_cond = max(available, key=lambda cond: deficits[cond])
        record, _, _ = by_condition[chosen_cond].pop(0)
        ordered.append(record)
        taken[chosen_cond] += 1

    return ordered


def _allocate_cages_to_splits(cage_to_records, split_fracs, rng):
    split_names = ['train', 'val', 'test']
    split_records = {k: [] for k in split_names}
    split_counts = {k: 0 for k in split_names}

    total_records = sum(len(v) for v in cage_to_records.values())
    target_counts = {
        name: int(round(total_records * frac))
        for name, frac in zip(split_names, split_fracs)
    }
    # Keep exact total by putting any rounding residue in train.
    target_counts['train'] += total_records - sum(target_counts.values())

    cages = list(cage_to_records.keys())
    rng.shuffle(cages)
    cages.sort(key=lambda c: len(cage_to_records[c]), reverse=True)

    for cage in cages:
        cage_records = cage_to_records[cage]
        deficits = {
            name: target_counts[name] - split_counts[name]
            for name in split_names
        }

        best_split = max(deficits, key=lambda name: deficits[name])
        if deficits[best_split] < len(cage_records):
            best_split = min(split_names, key=lambda name: split_counts[name])

        split_records[best_split].extend(cage_records)
        split_counts[best_split] += len(cage_records)

    return split_records


def build_group_stratified_split(records, split_fracs=(0.75, 0.15, 0.10), seed=1337):
    split_names = ['train', 'val', 'test']
    final_split = {k: [] for k in split_names}

    by_condition = defaultdict(list)
    for record in records:
        by_condition[record['condition']].append(record)

    for idx, condition in enumerate(sorted(by_condition.keys())):
        cond_rng = random.Random(seed + (idx + 1) * 1000)
        cage_to_records = defaultdict(list)
        for record in by_condition[condition]:
            cage_to_records[record['cage']].append(record['name'])

        split_for_condition = _allocate_cages_to_splits(cage_to_records, split_fracs, cond_rng)
        for split_name in split_names:
            final_split[split_name].extend(split_for_condition[split_name])

    for split_name in split_names:
        random.Random(seed + len(split_name)).shuffle(final_split[split_name])

    all_names = set(final_split['train']) | set(final_split['val']) | set(final_split['test'])
    assert len(all_names) == len(records), 'Split error: some records were dropped or duplicated'
    assert not (set(final_split['train']) & set(final_split['val'])), 'Split leakage: train/val overlap'
    assert not (set(final_split['train']) & set(final_split['test'])), 'Split leakage: train/test overlap'
    assert not (set(final_split['val']) & set(final_split['test'])), 'Split leakage: val/test overlap'

    return final_split


def _stratified_subset_from_train(train_names, target_size, seed=1337):
    if target_size >= len(train_names):
        return list(train_names)

    by_condition = defaultdict(list)
    for name in train_names:
        condition, _ = parse_record_metadata(name)
        by_condition[condition].append(name)

    for idx, condition in enumerate(sorted(by_condition.keys())):
        random.Random(seed + 37 * (idx + 1)).shuffle(by_condition[condition])

    total = len(train_names)
    raw_targets = {
        condition: target_size * len(names) / total
        for condition, names in by_condition.items()
    }
    per_condition = {
        condition: min(int(raw_targets[condition]), len(names))
        for condition, names in by_condition.items()
    }

    assigned = sum(per_condition.values())
    remainder = target_size - assigned
    if remainder > 0:
        order = sorted(
            by_condition.keys(),
            key=lambda c: (raw_targets[c] - per_condition[c]),
            reverse=True
        )
        for condition in order:
            if remainder == 0:
                break
            if per_condition[condition] < len(by_condition[condition]):
                per_condition[condition] += 1
                remainder -= 1

    if remainder > 0:
        for condition in sorted(by_condition.keys()):
            if remainder == 0:
                break
            room = len(by_condition[condition]) - per_condition[condition]
            if room <= 0:
                continue
            take = min(room, remainder)
            per_condition[condition] += take
            remainder -= take

    subset = []
    for condition in sorted(by_condition.keys()):
        n_take = per_condition[condition]
        subset.extend(by_condition[condition][:n_take])

    random.Random(seed + 999).shuffle(subset)
    return subset


def make_split_yaml(split_path, split_dictionary):
    total = len(split_dictionary['train']) + len(split_dictionary['val']) + len(split_dictionary['test'])
    if total == 0:
        raise ValueError('Cannot write empty split file')

    split_dict = {
        'metadata': {
            'split': [
                len(split_dictionary['train']) / total,
                len(split_dictionary['val']) / total,
                len(split_dictionary['test']) / total,
            ]
        },
        'train': split_dictionary['train'],
        'val': split_dictionary['val'],
        'test': split_dictionary['test']
    }

    with open(split_path, 'w') as f:
        yaml.safe_dump(split_dict, f, sort_keys=False)

def create_incremental_splits(
    data_path,
    class_names,
    splits_dir,
    total_splits=7,
    initial_frac=0.4,
    increment_frac=0.1,
    train_val_test=(0.75, 0.15, 0.10),
    seed=1337,
):
    records = get_labeled_records(data_path)
    if len(records) < 10:
        raise ValueError(f'Not enough labeled records to split: {len(records)}')

    base_split = build_group_stratified_split(records, split_fracs=train_val_test, seed=seed)

    train_pool = base_split['train']
    val_names = base_split['val']
    test_names = base_split['test']

    ordered_train_pool = _build_residual_priority_train_order(
        data_path=data_path,
        train_pool=train_pool,
        class_names=class_names,
        seed=seed,
    )

    if len(val_names) == 0 or len(test_names) == 0:
        raise ValueError('Validation or test split is empty. Adjust train_val_test or dataset composition.')

    total_train_max = len(train_pool)

    initial = max(1, int(total_train_max * initial_frac))
    increment = max(1, int(total_train_max * increment_frac))

    for i in range(total_splits):
        num_train = min(initial + i * increment, total_train_max)
        # Nested incremental schedule: split_{i+1} is always a superset of split_i.
        train_names = ordered_train_pool[:num_train]

        split_dict = {
            'train': train_names,
            'val': val_names,
            'test': test_names,
        }

        split_path = os.path.join(splits_dir, f'split_{i+1}.yaml')
        make_split_yaml(split_path, split_dict)

        print(
            f'[+] Split {i+1} creado con '
            f'{len(train_names)} train, {len(val_names)} val, {len(test_names)} test'
        )

# def create_splits_for_behaviour() :



def find_latest_model_dir(models_dir):
    all_dirs = [d for d in os.listdir(models_dir)
                if os.path.isdir(os.path.join(models_dir, d)) and 'feature_extractor_train' in d]
    if not all_dirs:
        return None
    return os.path.join(models_dir, sorted(all_dirs)[-1])

def find_best_ckpt(checkpoints_dir):
    ckpts = [f for f in os.listdir(checkpoints_dir)
             if f.endswith('.ckpt') and f != 'last.ckpt']
    if not ckpts:
        return None

    epoch_pattern = re.compile(r'epoch=(\d+)')
    parsed = []
    for ckpt in ckpts:
        match = epoch_pattern.search(ckpt)
        if match:
            parsed.append((int(match.group(1)), ckpt))

    if parsed:
        best_name = max(parsed, key=lambda x: x[0])[1]
        return os.path.join(checkpoints_dir, best_name)

    ckpts_with_mtime = [
        (os.path.getmtime(os.path.join(checkpoints_dir, ckpt)), ckpt)
        for ckpt in ckpts
    ]
    best_name = max(ckpts_with_mtime, key=lambda x: x[0])[1]
    return os.path.join(checkpoints_dir, best_name)


def _parse_epoch_from_ckpt_name(ckpt_name):
    match = re.search(r'epoch=(\d+)', ckpt_name)
    if not match:
        return None
    return int(match.group(1))


def find_best_ckpt_by_val_metric(
    checkpoints_dir,
    metrics_h5_path,
    metric_name='f1_class_mean_nobg',
):
    ckpt_names = [
        f for f in os.listdir(checkpoints_dir)
        if f.endswith('.ckpt') and f != 'last.ckpt'
    ]
    if not ckpt_names:
        return None

    epoch_to_ckpt = {}
    for ckpt_name in ckpt_names:
        epoch = _parse_epoch_from_ckpt_name(ckpt_name)
        if epoch is not None:
            epoch_to_ckpt[epoch] = ckpt_name

    if not epoch_to_ckpt:
        return find_best_ckpt(checkpoints_dir)

    if not os.path.isfile(metrics_h5_path):
        return find_best_ckpt(checkpoints_dir)

    try:
        with h5py.File(metrics_h5_path, 'r') as f:
            if 'val' not in f or metric_name not in f['val']:
                return find_best_ckpt(checkpoints_dir)

            metric_values = f['val'][metric_name][()]
            if metric_values.ndim != 1 or metric_values.size == 0:
                return find_best_ckpt(checkpoints_dir)

            mode_min = metric_name.lower().endswith('loss')
            if mode_min:
                best_epoch = int(np.nanargmin(metric_values))
            else:
                best_epoch = int(np.nanargmax(metric_values))
    except Exception:
        return find_best_ckpt(checkpoints_dir)

    if best_epoch in epoch_to_ckpt:
        return os.path.join(checkpoints_dir, epoch_to_ckpt[best_epoch])

    lower_or_equal = [ep for ep in epoch_to_ckpt.keys() if ep <= best_epoch]
    if lower_or_equal:
        chosen_epoch = max(lower_or_equal)
    else:
        chosen_epoch = min(epoch_to_ckpt.keys(), key=lambda ep: abs(ep - best_epoch))

    return os.path.join(checkpoints_dir, epoch_to_ckpt[chosen_epoch])


def extract_epoch_from_ckpt_name(ckpt_path):
    if not ckpt_path:
        return None

    match = re.search(r'epoch=(\d+)', os.path.basename(ckpt_path))
    if not match:
        return None
    return int(match.group(1))


def promote_ckpt_for_carryover(
    checkpoints_dir,
    selected_ckpt,
    min_epoch=1,
    fallback_to_last=True,
):
    """Select a safer checkpoint for split-to-split carryover.

    If the selected checkpoint is from an early epoch (e.g., epoch 0), this
    function tries to promote it to a checkpoint with epoch >= min_epoch.
    If none exists, it can fall back to last.ckpt.
    """
    if not selected_ckpt or min_epoch <= 0:
        return selected_ckpt

    selected_epoch = extract_epoch_from_ckpt_name(selected_ckpt)
    if selected_epoch is not None and selected_epoch >= min_epoch:
        return selected_ckpt

    parsed = []
    for ckpt_name in os.listdir(checkpoints_dir):
        if not ckpt_name.endswith('.ckpt') or ckpt_name == 'last.ckpt':
            continue
        ep = _parse_epoch_from_ckpt_name(ckpt_name)
        if ep is None:
            continue
        if ep >= min_epoch:
            parsed.append((ep, ckpt_name))

    if parsed:
        promoted_name = max(parsed, key=lambda x: x[0])[1]
        return os.path.join(checkpoints_dir, promoted_name)

    if fallback_to_last:
        last_ckpt = os.path.join(checkpoints_dir, 'last.ckpt')
        if os.path.isfile(last_ckpt):
            return last_ckpt

    return selected_ckpt


class SoftF1Loss(nn.Module):
    """Differentiable F1 surrogate for multilabel classification."""

    def __init__(self, eps=1e-7, ignore_index=-1):
        super().__init__()
        self.eps = eps
        self.ignore_index = ignore_index

    def forward(self, outputs, label):
        if outputs.shape != label.shape and (1, *label.shape) == outputs.shape:
            label = label.unsqueeze(0)
        if outputs.shape != label.shape:
            raise ValueError(f'Shape mismatch SoftF1Loss: {outputs.shape} vs {label.shape}')

        if outputs.ndim == 3:
            _, k, _ = outputs.shape
            outputs = outputs.permute(0, 2, 1).contiguous().view(-1, k)
            label = label.permute(0, 2, 1).contiguous().view(-1, k)

        label = label.float()
        mask = (label != self.ignore_index).float().to(outputs.device)
        label = torch.clamp(label, 0.0, 1.0) * mask

        probs = torch.sigmoid(outputs)
        probs = torch.clamp(probs, self.eps, 1.0 - self.eps) * mask

        tp = (probs * label).sum(dim=0)
        fp = (probs * (1.0 - label)).sum(dim=0)
        fn = ((1.0 - probs) * label).sum(dim=0)

        soft_f1 = (2.0 * tp + self.eps) / (2.0 * tp + fp + fn + self.eps)
        return 1.0 - soft_f1.mean()


class BCEFocalWithSoftF1(nn.Module):
    """Adds a soft-F1 penalty on top of BCE/Focal to stabilize rare-class learning."""

    def __init__(self, base_criterion: nn.Module, soft_f1_weight: float = 0.0):
        super().__init__()
        self.base_criterion = base_criterion
        self.soft_f1_weight = float(soft_f1_weight)
        self.soft_f1 = SoftF1Loss()

    def forward(self, outputs, label):
        base = self.base_criterion(outputs, label)
        if self.soft_f1_weight <= 0:
            return base
        return base + self.soft_f1_weight * self.soft_f1(outputs, label)


def _clip_pos_weight(pos_weight, pos_weight_cap=None, device=None):
    if pos_weight is None:
        return None

    if isinstance(pos_weight, np.ndarray):
        pos_weight = torch.from_numpy(pos_weight).float()
    elif torch.is_tensor(pos_weight):
        pos_weight = pos_weight.float()
    else:
        return pos_weight

    if pos_weight_cap is not None and pos_weight_cap > 0:
        pos_weight = torch.clamp(pos_weight, min=0.0, max=float(pos_weight_cap))

    if device is not None:
        pos_weight = pos_weight.to(device)
    return pos_weight


def build_stable_criterion(
    cfg,
    model,
    data_info,
    device=None,
    pos_weight_cap=None,
    soft_f1_weight=0.0,
):
    final_activation = cfg.feature_extractor.final_activation
    if final_activation == 'softmax':
        weight = data_info['loss_weight'] if 'loss_weight' in data_info else None
        data_criterion = CrossEntropyLoss(weight=weight)
    elif final_activation == 'sigmoid':
        pos_weight = data_info.get('pos_weight', None)
        pos_weight = _clip_pos_weight(pos_weight, pos_weight_cap=pos_weight_cap, device=device)

        data_criterion = BinaryFocalLoss(
            pos_weight=pos_weight,
            gamma=float(cfg.train.loss_gamma),
            label_smoothing=float(cfg.train.label_smoothing),
        )
        data_criterion = BCEFocalWithSoftF1(
            base_criterion=data_criterion,
            soft_f1_weight=soft_f1_weight,
        )
    else:
        raise NotImplementedError(f'Unsupported final_activation: {final_activation}')

    regularization_criterion = get_regularization_loss(cfg, model)
    criterion = ClassificationLoss(data_criterion, regularization_criterion)
    if device is not None:
        criterion = criterion.to(device)
    return criterion


def install_stable_criterion_patch(pos_weight_cap=None, soft_f1_weight=0.0):
    """Patch DeepEthogram get_criterion to support weight clipping and soft-F1."""
    original_get_criterion = deg_fe_train.get_criterion

    if pos_weight_cap is None and (soft_f1_weight is None or soft_f1_weight <= 0):
        return original_get_criterion, False

    def _patched_get_criterion(cfg, model, data_info, device=None):
        return build_stable_criterion(
            cfg=cfg,
            model=model,
            data_info=data_info,
            device=device,
            pos_weight_cap=pos_weight_cap,
            soft_f1_weight=soft_f1_weight,
        )

    deg_fe_train.get_criterion = _patched_get_criterion
    return original_get_criterion, True


class StrictValEarlyStopping:
    """Val-metric early stopper compatible with DeepEthogram StopperCallback."""

    def __init__(
        self,
        patience=8,
        mode='max',
        min_delta=1e-3,
        start_epoch=0,
        num_epochs=1000,
        early_stopping_begins=0,
    ):
        self.name = 'early'
        self.patience = int(max(1, patience))
        self.mode = (mode or 'max').lower()
        if self.mode not in {'max', 'min'}:
            raise ValueError(f'Invalid early stop mode: {mode}')
        self.min_delta = float(max(0.0, min_delta))
        self.epoch_counter = int(start_epoch)
        self.num_epochs = int(num_epochs)
        self.early_stopping_begins = int(max(0, early_stopping_begins))
        self.best_score = None
        self.counter = 0

    def _is_improvement(self, score):
        if self.best_score is None:
            return True
        if self.mode == 'max':
            return score > (self.best_score + self.min_delta)
        return score < (self.best_score - self.min_delta)

    def step(self, score):
        self.epoch_counter += 1

        if score is None or not np.isfinite(score):
            return False, True

        if self.epoch_counter < self.early_stopping_begins:
            # Warmup phase: do not accumulate patience penalties yet.
            if self.best_score is None or self._is_improvement(score):
                self.best_score = float(score)
            return False, False

        if self.epoch_counter == self.early_stopping_begins:
            # Reset monitoring state exactly when strict early-stop starts.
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
        if self.epoch_counter >= self.early_stopping_begins and self.counter >= self.patience:
            should_stop = True

        return best, should_stop

    def __call__(self, score):
        return self.step(score)


def install_val_stopper_patch(early_mode='max', early_min_delta=1e-3):
    """Patch DeepEthogram get_stopper so stopping_type='early' monitors val metric reliably."""
    original_get_stopper = deg_fe_train.get_stopper

    def _patched_get_stopper(cfg):
        stopping_type = str(cfg.train.stopping_type)
        if stopping_type != 'early':
            return original_get_stopper(cfg)

        return StrictValEarlyStopping(
            patience=int(cfg.train.patience),
            mode=early_mode,
            min_delta=early_min_delta,
            start_epoch=0,
            num_epochs=int(cfg.train.num_epochs),
            early_stopping_begins=int(cfg.train.early_stopping_begins),
        )

    deg_fe_train.get_stopper = _patched_get_stopper
    return original_get_stopper

def run_incremental_training(
    project_path,
    total_splits=7,
    start_split=1,
    initial_ratio=0.4,
    increment_ratio=0.1,
    train_val_test=(0.75, 0.15, 0.10),
    split_seed=1337,
    regenerate_splits=False,
    scheduler='plateau',
    stopping_type='early',
    early_stop_mode='max',
    early_stop_min_delta=1e-3,
    metric_selection='f1_class_mean_nobg',
    base_lr=1e-4,
    lr_decay_per_split=0.8,
    min_split_lr=2e-5,
    num_epochs=90,
    epoch_increment_per_split=40,
    steps_train=200,
    steps_val=200,
    loss_weight_exp=1.5,
    oversampling_exp=0.2,
    loss_gamma=1.0,
    label_smoothing=0.05,
    pos_weight_cap=None,
    soft_f1_weight=0.0,
    strict_plateau=True,
    plateau_min_lr=1e-7,
    plateau_patience=10,
    plateau_reduction_factor=0.5,
    early_stopping_begins=20,
    max_plateau_extensions=1,
    extension_epochs=80,
    carryover_policy='best',
    min_carryover_epoch=1,
    fallback_to_last_for_carryover=True,
    preset="deg_m",
    initial_checkpoint=None,
    feature_weights=None,
    flow_weights=None
):
    data_path = os.path.join(project_path, "DATA")
    splits_path = os.path.join(project_path, "SPLITS")
    models_dir = os.path.join(project_path, "models")
    class_names = get_project_class_names(project_path)
    os.makedirs(splits_path, exist_ok=True)

    carryover_policy = (carryover_policy or 'best').lower()
    if carryover_policy not in {'best', 'last'}:
        raise ValueError(
            f'carryover_policy invalido: {carryover_policy}. Debe ser "best" o "last".'
        )

    stopping_type = (stopping_type or 'early').lower()
    if stopping_type not in {'learning_rate', 'early', 'num_epochs'}:
        raise ValueError(
            f'stopping_type invalido: {stopping_type}. '
            'Debe ser learning_rate, early o num_epochs.'
        )

    early_stop_mode = (early_stop_mode or 'max').lower()
    if early_stop_mode not in {'max', 'min'}:
        raise ValueError(
            f'early_stop_mode invalido: {early_stop_mode}. Debe ser max o min.'
        )

    if start_split < 1 or start_split > total_splits:
        raise ValueError(
            f'start_split invalido: {start_split}. Debe estar entre 1 y {total_splits}.'
        )

    if not (0 < float(base_lr) < 1):
        raise ValueError(f'base_lr invalido: {base_lr}. Debe estar entre 0 y 1.')
    if not (0 < float(min_split_lr) < 1):
        raise ValueError(f'min_split_lr invalido: {min_split_lr}. Debe estar entre 0 y 1.')
    if not (0 < float(lr_decay_per_split) <= 1):
        raise ValueError(
            f'lr_decay_per_split invalido: {lr_decay_per_split}. '
            'Debe estar en (0, 1].'
        )

    expected_split_files = [os.path.join(splits_path, f'split_{i+1}.yaml') for i in range(total_splits)]
    missing_split_files = [f for f in expected_split_files if not os.path.isfile(f)]

    if regenerate_splits or missing_split_files:
        if missing_split_files:
            print(f'[!] Faltan {len(missing_split_files)} split files. Se regeneran splits.')
        else:
            print('[i] regenerate_splits=True -> regenerando splits.')

        create_incremental_splits(
            data_path,
            class_names,
            splits_path,
            total_splits,
            initial_ratio,
            increment_ratio,
            train_val_test=train_val_test,
            seed=split_seed,
        )
    else:
        print('[i] Reutilizando split files existentes. No se regeneran en este lanzamiento.')

    if initial_checkpoint:
        if not os.path.isfile(initial_checkpoint):
            raise FileNotFoundError(f'initial_checkpoint no existe: {initial_checkpoint}')
        feature_weights = initial_checkpoint
        print(f'[i] Checkpoint inicial manual: {feature_weights}')

    original_get_criterion, criterion_patch_active = install_stable_criterion_patch(
        pos_weight_cap=pos_weight_cap,
        soft_f1_weight=soft_f1_weight,
    )
    original_get_stopper = install_val_stopper_patch(
        early_mode=early_stop_mode,
        early_min_delta=early_stop_min_delta,
    )
    if criterion_patch_active:
        print(
            '[i] Criterio estable activo: '
            f'pos_weight_cap={pos_weight_cap}, soft_f1_weight={soft_f1_weight}'
        )
    if stopping_type == 'early':
        print(
            '[i] Early stopping por VAL activo: '
            f'mode={early_stop_mode}, min_delta={early_stop_min_delta}, '
            f'patience={plateau_patience}, begins={early_stopping_begins}'
        )

    try:
        for i in range(start_split - 1, total_splits):
            split_idx = i + 1
            split_base_epochs = num_epochs + i * epoch_increment_per_split
            split_epochs = split_base_epochs
            raw_split_lr = float(base_lr) * (float(lr_decay_per_split) ** i)
            split_lr = max(min_split_lr, raw_split_lr)
            if split_lr > raw_split_lr:
                print(
                    '[i] LR clamped por min_split_lr: '
                    f'raw={raw_split_lr:.8g}, min_split_lr={float(min_split_lr):.8g}, '
                    f'usando lr={split_lr:.8g} en split {split_idx}'
                )
            if split_lr >= 1:
                raise ValueError(
                    f'Learning rate fuera de rango para split {split_idx}: {split_lr}. '
                    'Revisa base_lr/min_split_lr/lr_decay_per_split.'
                )
            extension_round = 0
            split_file = os.path.join(splits_path, f'split_{i+1}.yaml')
            split_done = False

            while not split_done:
                print(
                    f'\n[***] Entrenando split {split_idx} '
                    f'(epochs={split_epochs}, extension={extension_round})...\n'
                )

                cfg = make_config(
                    project_path=project_path,
                    config_list=['config', 'augs', 'model/feature_extractor', 'model/flow_generator', 'train', 'postprocessor', 'inference'],
                    run_type='train',
                    model='feature_extractor',
                    use_command_line=False,
                    preset=preset
                )

                cfg.feature_extractor.weights = feature_weights
                cfg.flow_generator.weights = flow_weights
                cfg.split.file = split_file
                cfg.split.train_val_test = list(train_val_test)
                cfg.split.reload = False
                cfg.validSplitsOnly = True
                cfg.own_split = True

                apply_coherent_augmentations(cfg)
                apply_training_recipe(
                    cfg,
                    scheduler=scheduler,
                    lr=split_lr,
                    num_epochs=split_epochs,
                    steps_train=steps_train,
                    steps_val=steps_val,
                    loss_weight_exp=loss_weight_exp,
                    oversampling_exp=oversampling_exp,
                    min_lr=plateau_min_lr,
                    patience=plateau_patience,
                    reduction_factor=plateau_reduction_factor,
                    stopping_type=stopping_type,
                    early_stopping_begins=early_stopping_begins,
                    loss_gamma=loss_gamma,
                    label_smoothing=label_smoothing,
                )

                print(
                    '[i] Control estricto de plateau: '
                    f'lr={cfg.train.lr}, min_lr={cfg.train.min_lr}, '
                    f'patience={cfg.train.patience}, '
                    f'factor={cfg.train.reduction_factor}, '
                    f'stopping_type={cfg.train.stopping_type}'
                )

                feature_extractor_train(cfg)

                print('[+] Entrenamiento terminado. Buscando mejores pesos...')
                latest_model_dir = find_latest_model_dir(models_dir)
                if not latest_model_dir:
                    print('[!] No se encontró el directorio del modelo')
                    return

                checkpoints_dir = os.path.join(latest_model_dir, 'lightning_checkpoints')
                metrics_h5 = os.path.join(latest_model_dir, 'classification_metrics.h5')
                wide_csv, long_csv = export_metrics_h5_to_csv(metrics_h5, cfg.project.class_names)
                if wide_csv and long_csv:
                    print(f'[+] CSV métricas exportado: {wide_csv}')
                    print(f'[+] CSV métricas long exportado: {long_csv}')
                else:
                    print('[!] No se pudo exportar métricas a CSV (archivo H5 no encontrado o vacío)')

                if carryover_policy == 'last':
                    best_ckpt = os.path.join(checkpoints_dir, 'last.ckpt')
                    if not os.path.isfile(best_ckpt):
                        print('[!] No se encontró last.ckpt para arrastre')
                        return
                else:
                    best_ckpt = find_best_ckpt_by_val_metric(
                        checkpoints_dir=checkpoints_dir,
                        metrics_h5_path=metrics_h5,
                        metric_name=metric_selection,
                    )

                if not best_ckpt:
                    print('[!] No se encontró .ckpt bueno')
                    return

                if carryover_policy == 'best':
                    carryover_ckpt = promote_ckpt_for_carryover(
                        checkpoints_dir=checkpoints_dir,
                        selected_ckpt=best_ckpt,
                        min_epoch=min_carryover_epoch,
                        fallback_to_last=fallback_to_last_for_carryover,
                    )

                    if carryover_ckpt != best_ckpt:
                        print(
                            '[i] Ajuste de arrastre: best seleccionado demasiado temprano. '
                            f'Se usará para el siguiente split: {carryover_ckpt}'
                        )
                    best_ckpt = carryover_ckpt

                try:
                    carryover_marker = os.path.join(latest_model_dir, 'carryover_checkpoint.txt')
                    with open(carryover_marker, 'w', encoding='utf-8') as f:
                        f.write(best_ckpt + '\n')
                except Exception:
                    pass

                print(f'[✓] Mejores pesos encontrados: {best_ckpt}')
                feature_weights = best_ckpt

                if not strict_plateau:
                    split_done = True
                else:
                    best_epoch = extract_epoch_from_ckpt_name(best_ckpt)
                    hit_epoch_cap = best_epoch is not None and best_epoch >= (split_epochs - 1)

                    if hit_epoch_cap and extension_round < max_plateau_extensions:
                        extension_round += 1
                        split_epochs += extension_epochs
                        print(
                            '[i] No se observó plateau claro (se alcanzó el tope de epochs). '
                            f'Se extiende split {split_idx} a {split_epochs} epochs.'
                        )
                        time.sleep(3)
                        continue

                    if hit_epoch_cap and extension_round >= max_plateau_extensions:
                        print(
                            '[!] Se alcanzó el máximo de extensiones sin evidencia fuerte de plateau. '
                            'Se continúa con el siguiente split para no bloquear el pipeline.'
                        )

                    split_done = True

                time.sleep(5)
    finally:
        deg_fe_train.get_stopper = original_get_stopper
        if criterion_patch_active:
            deg_fe_train.get_criterion = original_get_criterion


def _parse_args():
    parser = argparse.ArgumentParser(
        description='Entrenamiento incremental FE con reanudacion por split/checkpoint.'
    )
    parser.add_argument(
        '--project-path',
        default=r'G:\LBN\Maternal_auto_classification_train_deepethogram',
        help='Ruta del proyecto DeepEthogram.'
    )
    parser.add_argument('--total-splits', type=int, default=7)
    parser.add_argument('--start-split', type=int, default=1)
    parser.add_argument(
        '--initial-checkpoint',
        default=None,
        help='Checkpoint inicial manual para arrancar el split indicado.'
    )
    parser.add_argument(
        '--carryover-policy', '--carry-over-policy',
        dest='carryover_policy',
        choices=['best', 'last'],
        default='best',
        help='Que checkpoint usar para continuar al siguiente split.'
    )
    parser.add_argument(
        '--stopping-type',
        choices=['learning_rate', 'early', 'num_epochs'],
        default='early',
        help='Tipo de parada de entrenamiento. early = por metrica de validacion.'
    )
    parser.add_argument(
        '--early-stop-mode',
        choices=['max', 'min'],
        default='max',
        help='Direccion de mejora para early stop (max para F1, min para loss).'
    )
    parser.add_argument(
        '--early-stop-min-delta',
        type=float,
        default=1e-3,
        help='Mejora minima para resetear patience en early stop.'
    )
    parser.add_argument('--metric-selection', default='f1_class_mean_nobg')
    parser.add_argument('--num-epochs', type=int, default=180)
    parser.add_argument('--epoch-increment-per-split', type=int, default=40)
    parser.add_argument('--steps-train', type=int, default=200)
    parser.add_argument('--steps-val', type=int, default=200)
    parser.add_argument('--base-lr', type=float, default=1e-4)
    parser.add_argument('--lr-decay-per-split', type=float, default=0.8)
    parser.add_argument(
        '--min-split-lr',
        type=float,
        default=1e-7,
        help='LR minima por split. El LR efectivo sera max(min_split_lr, base_lr * decay^(split-1)).'
    )
    parser.add_argument('--split-seed', type=int, default=1337)
    parser.add_argument('--initial-ratio', type=float, default=0.4)
    parser.add_argument('--increment-ratio', type=float, default=0.1)
    parser.add_argument(
        '--regenerate-splits',
        action='store_true',
        help='Si se activa, regenera split_*.yaml antes de entrenar.'
    )
    parser.add_argument('--scheduler', default='plateau')
    parser.add_argument('--strict-plateau', action='store_true', default=True)
    parser.add_argument('--no-strict-plateau', dest='strict_plateau', action='store_false')
    parser.add_argument('--plateau-min-lr', type=float, default=1e-7)
    parser.add_argument('--plateau-patience', type=int, default=10)
    parser.add_argument('--plateau-reduction-factor', type=float, default=0.5)
    parser.add_argument('--early-stopping-begins', type=int, default=20)
    parser.add_argument('--max-plateau-extensions', type=int, default=1)
    parser.add_argument('--extension-epochs', type=int, default=80)
    parser.add_argument('--min-carryover-epoch', type=int, default=1)
    parser.add_argument('--fallback-to-last-for-carryover', action='store_true', default=True)
    parser.add_argument('--no-fallback-to-last-for-carryover', dest='fallback_to_last_for_carryover', action='store_false')
    parser.add_argument('--loss-weight-exp', type=float, default=1.5)
    parser.add_argument('--oversampling-exp', type=float, default=0.2)
    parser.add_argument('--loss-gamma', type=float, default=1.0)
    parser.add_argument('--label-smoothing', type=float, default=0.05)
    parser.add_argument(
        '--pos-weight-cap',
        type=float,
        default=None,
        help='Limite superior para pos_weight en BCE/Focal (None = sin clipping).'
    )
    parser.add_argument(
        '--soft-f1-weight',
        type=float,
        default=0.0,
        help='Peso de regularizacion soft-F1: loss_total = loss_base + w*(1-softF1).'
    )
    parser.add_argument('--preset', default='deg_m')
    parser.add_argument(
        '--feature-weights',
        default=r'G:\LBN\Maternal_auto_classification_train_deepethogram\models\pretrained_models\200410_142156_hidden_two_stream_kinetics_degm\checkpoint.pt'
    )
    parser.add_argument(
        '--flow-weights',
        default=r'G:\LBN\Maternal_auto_classification_train_deepethogram\models\260401_184909_flow_generator_train\lightning_checkpoints\last.ckpt'
    )
    return parser.parse_args()

if __name__ == '__main__':
    args = _parse_args()

    run_incremental_training(
        project_path=args.project_path,
        total_splits=args.total_splits,
        start_split=args.start_split,
        initial_ratio=args.initial_ratio,
        increment_ratio=args.increment_ratio,
        train_val_test=(0.75, 0.15, 0.10),
        split_seed=args.split_seed,
        regenerate_splits=args.regenerate_splits,
        scheduler=args.scheduler,
        stopping_type=args.stopping_type,
        early_stop_mode=args.early_stop_mode,
        early_stop_min_delta=args.early_stop_min_delta,
        metric_selection=args.metric_selection,
        base_lr=args.base_lr,
        lr_decay_per_split=args.lr_decay_per_split,
        min_split_lr=args.min_split_lr,
        num_epochs=args.num_epochs,
        epoch_increment_per_split=args.epoch_increment_per_split,
        steps_train=args.steps_train,
        steps_val=args.steps_val,
        loss_weight_exp=args.loss_weight_exp,
        oversampling_exp=args.oversampling_exp,
        loss_gamma=args.loss_gamma,
        label_smoothing=args.label_smoothing,
        pos_weight_cap=args.pos_weight_cap,
        soft_f1_weight=args.soft_f1_weight,
        strict_plateau=args.strict_plateau,
        plateau_min_lr=args.plateau_min_lr,
        plateau_patience=args.plateau_patience,
        plateau_reduction_factor=args.plateau_reduction_factor,
        early_stopping_begins=args.early_stopping_begins,
        max_plateau_extensions=args.max_plateau_extensions,
        extension_epochs=args.extension_epochs,
        carryover_policy=args.carryover_policy,
        min_carryover_epoch=args.min_carryover_epoch,
        fallback_to_last_for_carryover=args.fallback_to_last_for_carryover,
        preset=args.preset,
        initial_checkpoint=args.initial_checkpoint,
        feature_weights=args.feature_weights,
        flow_weights=args.flow_weights,
    )
