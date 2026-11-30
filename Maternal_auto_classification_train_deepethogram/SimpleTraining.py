import os
import yaml
import time
import random
from deepethogram.feature_extractor.train import feature_extractor_train
from deepethogram.configuration import make_config
from training_utils import apply_coherent_augmentations, apply_training_recipe, export_metrics_h5_to_csv


def find_latest_model_dir(models_dir):
    all_dirs = [
        d for d in os.listdir(models_dir)
        if os.path.isdir(os.path.join(models_dir, d)) and 'feature_extractor_train' in d
    ]
    if not all_dirs:
        return None
    return os.path.join(models_dir, sorted(all_dirs)[-1])

project_path = r"D:\LBN\Maternal_auto_classification_train_deepethogram"
split_file = os.path.join(project_path, "SPLITS", "split_7.yaml")
if not os.path.isfile(split_file):
    raise FileNotFoundError(
        f"Split file not found: {split_file}. Run complexTraining_FE.py first to generate stratified splits."
    )

cfg = make_config(
    project_path=project_path,
    config_list=['config', 'augs', 'model/feature_extractor', 'model/flow_generator', 'train', 'postprocessor', 'inference'],
    run_type='train',
    model='feature_extractor',
    use_command_line=False,
    preset="deg_m"
    )

cfg.feature_extractor.weights = r"D:\LBN\Maternal_auto_classification_train_deepethogram\models\250627_042102_feature_extractor_train\lightning_checkpoints\epoch=1-step=1999.ckpt"
cfg.flow_generator.weights = r"D:\LBN\Maternal_auto_classification_train_deepethogram\models\250616_164900_flow_generator_train\lightning_checkpoints\epoch=1-step=1999.ckpt"
cfg.split.train_val_test = [0.75, 0.15, 0.10]
cfg.split.reload=False
cfg.validSplitsOnly= True
cfg.own_split = True
cfg.split.file = split_file

apply_coherent_augmentations(cfg)
apply_training_recipe(
    cfg,
    scheduler='plateau',
    num_epochs=180,
    steps_train=300,
    steps_val=300,
    loss_weight_exp=1.5,
    oversampling_exp=0.2,
)

feature_extractor_train(cfg)

latest_model_dir = find_latest_model_dir(os.path.join(project_path, 'models'))
if latest_model_dir:
    metrics_h5 = os.path.join(latest_model_dir, 'classification_metrics.h5')
    wide_csv, long_csv = export_metrics_h5_to_csv(metrics_h5, cfg.project.class_names)
    if wide_csv and long_csv:
        print(f'[+] CSV métricas exportado: {wide_csv}')
        print(f'[+] CSV métricas long exportado: {long_csv}')
    else:
        print('[!] No se pudo exportar métricas a CSV (archivo H5 no encontrado o vacío)')