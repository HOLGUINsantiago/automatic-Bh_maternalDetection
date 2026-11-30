import os

import torch

from deepethogram.configuration import make_config
from deepethogram.feature_extractor.inference import feature_extractor_inference
from deepethogram.sequence.inference import sequence_inference

if __name__ == '__main__':
    torch.cuda.empty_cache()

    project_path = r"G:\LBN\Maternal_auto_classification_infer"

    data_path = os.path.join(project_path, "DATA")
    all_records = [d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))]

    dirs_to_infer = []
    for record in all_records:
        record_path = os.path.join(data_path, record)
        has_output = any(
            name == "output.h5" or name.endswith("_outputs.h5")
            for name in os.listdir(record_path)
        )
        if not has_output:
            dirs_to_infer.append(record_path)

    print("Registros a inferir (sin outputs previos):", len(dirs_to_infer))


    data_path = os.path.join(project_path, "DATA")
    feature_weights = r"G:\LBN\Maternal_auto_classification_infer\models\260328_173902_feature_extractor_train\lightning_checkpoints\epoch=8-step=5399.ckpt"
    flow_weights = r"G:\LBN\Maternal_auto_classification_infer\models\260328_173902_flow_generator_train\lightning_checkpoints\epoch=0-step=299.ckpt"

    cfg = make_config(
        project_path=project_path,
        config_list=['config', 'augs', 'model/feature_extractor', 'model/flow_generator', 'inference', 'postprocessor'],
        run_type='inference',
        model='feature_extractor',
        use_command_line=False,
        preset='deg_f'
    )

    # Pongo los pesos directamente en la config
    cfg.feature_extractor.weights = feature_weights
    cfg.flow_generator.weights = flow_weights

    # Lista de carpetas a inferir
    cfg.inference.directory_list = dirs_to_infer
    cfg.inference.overwrite = True

    cfg.postprocessor.min_bout_length = 10
    cfg.postprocessor.min_bout_per_behavior = [5] * 10

    cfg.compute.num_workers=8
    cfg.compute.batch_size=8

    feature_extractor_inference(cfg)

    cfg = make_config(
        project_path=project_path,
        config_list=['config', 'augs', 'model/sequence', 'inference', 'postprocessor'],
        run_type='inference',
        model='sequence',
        use_command_line=False
    )

    # cfg.sequence.weights = r"D:\LBN\Maternal_auto_classification_TS7_deepethogram\models\250603_145653_sequence_train\lightning_checkpoints\epoch=28-step=9685.ckpt"

    # cfg.inference.directory_list = dirs_to_infer
    # cfg.inference.overwrite = True

    # cfg.postprocessor.min_bout_length = 10
    # cfg.postprocessor.min_bout_per_behavior = [5] * 10

    # cfg.compute.num_workers=8
    # cfg.compute.batch_size=8

    # sequence_inference(cfg)
