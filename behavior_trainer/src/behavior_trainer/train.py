"""Hydra entry point: compose config, build the two-stream model, train, and evaluate honestly.

    python -m behavior_trainer.train                      # defaults (twostream_resnet50)
    python -m behavior_trainer.train model=twostream_convnext_tiny
    python -m behavior_trainer.train recipe.loss_gamma=2.0 trainer.max_epochs=40
    python -m behavior_trainer.train -m model=twostream_resnet50,twostream_convnext_tiny  # Hydra multirun
"""

import os

import hydra
import lightning as L
import numpy as np
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, OmegaConf

from .datamodule import BehaviorDataModule
from .models.two_stream import build_two_stream
from .lightning_module import BehaviorLitModule
from .losses import make_loss_weight
from .evaluate import evaluate_and_report
from .registry_results import log_run


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    L.seed_everything(cfg.get("seed", 1337), workers=True)

    class_names = list(cfg.data.class_names)

    # Hard-negative mining: oversample frames the current model confuses for a shortcut-prone class
    # (e.g. Eat_drink near the feeder). Built from a per-class logit cache; train split only.
    hardneg_map, hardneg_stride, hardneg_boost = None, int(cfg.data.get("extract_stride", 4)), 1.0
    hn = cfg.get("hardneg", None)
    if hn is not None and hn.get("enabled", False):
        from .hardneg import build_hardneg_map, summarize
        pkg_root_ = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        feat_dir = os.path.join(pkg_root_, "results", "features", str(hn.feat_source))
        cls_cfg = hn.get("cls", "Eat_drink")
        cls_names = [cls_cfg] if isinstance(cls_cfg, str) else list(cls_cfg)
        cidx = [class_names.index(str(c)) for c in cls_names]
        hardneg_map = build_hardneg_map(feat_dir, class_index=cidx,
                                        prob_threshold=float(hn.get("prob_threshold", 0.4)))
        hardneg_stride = int(hn.get("stride", hardneg_stride))
        hardneg_boost = float(hn.get("boost", 4.0))
        print(f"[hardneg] {cls_names} (idx {cidx}) boost={hardneg_boost} from {hn.feat_source}: "
              f"{summarize(hardneg_map)}")

    dm = BehaviorDataModule(
        data_path=cfg.data.data_path, split_file=cfg.data.split_file, class_names=class_names,
        num_images=cfg.data.num_flows + 1, resize=cfg.data.resize,
        batch_size=cfg.trainer.batch_size, num_workers=cfg.trainer.num_workers,
        train_stride=cfg.data.train_stride, eval_stride=cfg.data.eval_stride,
        test_stride=cfg.data.get("test_stride", None),
        oversampling_exp=cfg.recipe.oversampling_exp, samples_per_epoch=cfg.data.get("samples_per_epoch", None),
        hardneg_map=hardneg_map, hardneg_stride=hardneg_stride, hardneg_boost=hardneg_boost,
        data_roots=OmegaConf.to_container(cfg.data.get("data_roots", None) or [], resolve=True) or None,
    )
    dm.setup("fit")
    pos, neg = dm.class_pos_neg()
    pos_weight, _ = make_loss_weight(pos, neg, weight_exp=cfg.recipe.loss_weight_exp,
                                     weight_max=cfg.recipe.loss_weight_max)
    print("pos_weight (capped):", np.round(pos_weight, 2))

    if "streams" in cfg.model:  # multi-stream (2D/3D/three-stream) config
        from .models.multistream import build_multistream
        model = build_multistream(
            streams=OmegaConf.to_container(cfg.model.streams, resolve=True),
            num_classes=len(class_names), num_flows=cfg.data.num_flows,
            flow_generator_name=cfg.data.flow_generator, flow_checkpoint=cfg.data.flow_checkpoint,
            flow_div=cfg.data.flow_div, pretrained=cfg.model.get("pretrained", True),
            drop_rate=cfg.model.get("drop_rate", 0.25), pos=pos, neg=neg,
        )
    else:  # classic two-stream (single backbone name)
        model = build_two_stream(
            backbone=cfg.model.backbone, num_classes=len(class_names), num_flows=cfg.data.num_flows,
            flow_generator_name=cfg.data.flow_generator, flow_checkpoint=cfg.data.flow_checkpoint,
            flow_div=cfg.data.flow_div, pretrained=cfg.model.pretrained, drop_rate=cfg.model.drop_rate,
            flow_weight=cfg.model.flow_weight, pos=pos, neg=neg,
        )
    lit = BehaviorLitModule(
        model=model, class_names=class_names, num_images=cfg.data.num_flows + 1,
        pos_weight=pos_weight, aug_cfg=cfg.augmentation, mean=cfg.data.normalization.mean,
        std=cfg.data.normalization.std, loss_gamma=cfg.recipe.loss_gamma,
        label_smoothing=cfg.recipe.label_smoothing, lr=cfg.recipe.lr,
        weight_decay=cfg.recipe.weight_decay, min_lr=cfg.recipe.min_lr,
        plateau_patience=cfg.recipe.plateau_patience, plateau_factor=cfg.recipe.plateau_factor,
    )

    run_dir = os.getcwd()  # hydra sets cwd to the run dir
    # Stable per-experiment checkpoint dir (survives restarts / new hydra run dirs) so an
    # unstable machine can resume: save_last=True writes last.ckpt every epoch, and we auto-
    # resume from it if present. Keyed by backbone so different archs don't clash.
    pkg_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    model_name = str(cfg.model.get("name", cfg.model.get("backbone", "model")))
    # run_name keys the checkpoint dir so different experiments (e.g. aug variants) of the SAME
    # model don't overwrite/cross-resume each other. Defaults to the model name.
    run_name = str(cfg.get("run_name", None) or model_name)
    ckpt_dir = os.path.join(pkg_root, "results", "checkpoints", run_name)
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt = ModelCheckpoint(dirpath=ckpt_dir, monitor="val_mAP", mode="max", save_top_k=1,
                           save_last=True, filename="best-{epoch}-{val_mAP:.3f}")
    callbacks = [ckpt, LearningRateMonitor(logging_interval="epoch")]
    if cfg.trainer.early_stopping:
        callbacks.append(EarlyStopping(monitor="val_mAP", mode="max", patience=cfg.trainer.patience))

    trainer = L.Trainer(
        max_epochs=cfg.trainer.max_epochs, accelerator="gpu", devices=1,
        precision=cfg.trainer.precision, callbacks=callbacks,
        logger=TensorBoardLogger(save_dir=run_dir, name="tb"),
        limit_train_batches=cfg.trainer.get("limit_train_batches", 1.0),
        val_check_interval=cfg.trainer.get("val_check_interval", 1.0),
        log_every_n_steps=10,
    )
    # eval-only: load a checkpoint, fit val thresholds, evaluate on test at data.test_stride.
    # e.g. python -m behavior_trainer.train eval_only=true ckpt_path=... model=twostream_resnet50 data.test_stride=3
    if cfg.get("eval_only", False):
        import torch
        ckpt_path = cfg.get("ckpt_path", None) or os.path.join(ckpt_dir, "last.ckpt")
        lit.load_state_dict(torch.load(ckpt_path, map_location="cpu")["state_dict"], strict=False)
        print(f"[eval_only] loaded {ckpt_path}; fitting val thresholds then evaluating test")
        trainer.validate(lit, datamodule=dm)             # sets lit.val_thresholds
        report = evaluate_and_report(trainer, lit, dm, out_dir=run_dir, checkpoint_path=None)
        log_run(cfg, report, ckpt_path, run_dir)
        return report.summary().get("mAP_class_mean_nobg", 0.0)

    resume_ckpt = os.path.join(ckpt_dir, "last.ckpt")
    resume_from = resume_ckpt if (cfg.get("resume", True) and os.path.isfile(resume_ckpt)) else None
    if resume_from:
        print(f"[resume] continuing from {resume_from}")
    trainer.fit(lit, datamodule=dm, ckpt_path=resume_from)

    # Honest evaluation on the test split at val-fitted thresholds, then register the run.
    report = evaluate_and_report(trainer, lit, dm, out_dir=run_dir)
    log_run(cfg, report, ckpt.best_model_path, run_dir)
    return report.summary().get("mAP_class_mean_nobg", 0.0)  # Optuna objective


if __name__ == "__main__":
    main()
