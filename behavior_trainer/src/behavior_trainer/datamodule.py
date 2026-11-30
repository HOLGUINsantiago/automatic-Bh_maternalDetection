"""Lightning DataModule wiring DEG-format DATA + splits into train/val/test loaders."""

from typing import List, Optional

import numpy as np
import lightning as L
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data.dataset import VideoBehaviorDataset, load_split, discover_records


class BehaviorDataModule(L.LightningDataModule):
    def __init__(self, data_path: str, split_file: str, class_names: List[str],
                 num_images: int = 11, resize: int = 224, batch_size: int = 8,
                 num_workers: int = 0, train_stride: int = 1, eval_stride: int = 1,
                 test_stride: Optional[int] = None,
                 oversampling_exp: float = 0.35, samples_per_epoch: Optional[int] = None,
                 hardneg_map: Optional[dict] = None, hardneg_stride: int = 4,
                 hardneg_boost: float = 1.0, data_roots: Optional[list] = None):
        super().__init__()
        self.data_path, self.split_file = data_path, split_file
        self.data_roots = data_roots        # optional extra DATA roots (e.g. new cohorts) merged with data_path
        self.class_names, self.num_images, self.resize = class_names, num_images, resize
        self.batch_size, self.num_workers = batch_size, num_workers
        self.train_stride, self.eval_stride = train_stride, eval_stride
        # test can be evaluated more thoroughly than val (val runs every epoch, test once)
        self.test_stride = test_stride if test_stride is not None else eval_stride
        self.oversampling_exp, self.samples_per_epoch = oversampling_exp, samples_per_epoch
        self.hardneg_map, self.hardneg_stride, self.hardneg_boost = hardneg_map, hardneg_stride, hardneg_boost
        self._records = None
        self.train_ds = self.val_ds = self.test_ds = None

    def setup(self, stage: Optional[str] = None):
        roots = ([self.data_path] + list(self.data_roots)) if self.data_roots else self.data_path
        self._records = discover_records(roots)
        split = load_split(self.split_file)
        common = dict(data_path=self.data_path, class_names=self.class_names,
                      num_images=self.num_images, resize=self.resize, records=self._records)
        self.train_ds = VideoBehaviorDataset(keys=split["train"], stride=self.train_stride, **common)
        self.val_ds = VideoBehaviorDataset(keys=split["val"], stride=self.eval_stride, **common)
        self.test_ds = VideoBehaviorDataset(keys=split["test"], stride=self.test_stride, **common)

    def class_pos_neg(self):
        return self.train_ds.class_pos_neg()

    def train_dataloader(self):
        weights = self.train_ds.sample_weights(
            self.oversampling_exp, hardneg_map=self.hardneg_map,
            hardneg_stride=self.hardneg_stride, hardneg_boost=self.hardneg_boost)
        n = self.samples_per_epoch or len(self.train_ds)
        sampler = WeightedRandomSampler(weights, num_samples=n, replacement=True)
        return DataLoader(self.train_ds, batch_size=self.batch_size, sampler=sampler,
                          num_workers=self.num_workers, pin_memory=True, drop_last=True,
                          persistent_workers=self.num_workers > 0)

    def _eval_loader(self, ds):
        return DataLoader(ds, batch_size=self.batch_size, shuffle=False,
                          num_workers=self.num_workers, pin_memory=True,
                          persistent_workers=self.num_workers > 0)

    def val_dataloader(self):
        return self._eval_loader(self.val_ds)

    def test_dataloader(self):
        return self._eval_loader(self.test_ds)
