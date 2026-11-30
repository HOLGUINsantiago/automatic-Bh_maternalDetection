import os
from deepethogram.feature_extractor.inference import feature_extractor_inference
from deepethogram.configuration import make_config
from deepethogram.sequence.inference import sequence_inference
import os
import torch

if __name__ == '__main__':
    torch.cuda.empty_cache()

    project_path = r"G:\LBN\Maternal_auto_classification_infer"

    data_path = os.path.join(project_path, "DATA")
    all_records = [d for d in os.listdir(data_path) if os.path.isdir(os.path.join(data_path, d))]

    dirs_to_infer = []
    for record in all_records:
        output_file = os.path.join(data_path, record, "output.h5")
        if not os.path.isfile(output_file):
            dirs_to_infer.append(os.path.join(data_path, record))

    print("Registros a inferir (sin output.h5):", len(dirs_to_infer))

    data_path = os.path.join(project_path, "DATA")
    feature_weights = r"G:\LBN\Maternal_auto_classification_infer\models\260328_173902_feature_extractor_train\lightning_checkpoints\epoch=8-step=5399.ckpt"
    flow_weights = r"G:\LBN\Maternal_auto_classification_infer\models\260328_173903_flow_generator_train\lightning_checkpoints\epoch=11-step=3599.ckpt"

    cfg = make_config(
        project_path=project_path,
        config_list=['config', 'augs', 'model/feature_extractor', 'model/flow_generator', 'inference', 'postprocessor'],
        run_type='inference',
        model='feature_extractor',
        use_command_line=False,
        preset="deg_f"  
    )

    # Pongo los pesos directamente en la config
    cfg.feature_extractor.weights = feature_weights
    cfg.flow_generator.weights = flow_weights

    # Lista de carpetas a inferir
    cfg.inference.directory_list = dirs_to_infer
    cfg.inference.overwrite = True

    # Per-class minimum bout length (frames). A flat [5]*10 deletes genuine short
    # episodes of the rare/brief behaviours (Kicking, Carryingpups, Selfgrooming,
    # Groomingpups), which is one reason they "disappear" at inference. Keep the
    # smoothing generous for the stable long behaviours, minimal for short rare ones.
    # Class order: background, Onnest, Offnest, ABN, Carryingpups, Selfgrooming,
    #              Eat_drink, Kicking, Groomingpups, Build
    MIN_BOUT_PER_BEHAVIOR = [0, 10, 10, 5, 1, 2, 5, 1, 2, 3]
    cfg.postprocessor.min_bout_length = 10
    cfg.postprocessor.min_bout_per_behavior = MIN_BOUT_PER_BEHAVIOR

    # Si trop lent, changer ça :
    cfg.compute.num_workers=4
    cfg.compute.batch_size=4

    feature_extractor_inference(cfg)

    cfg = make_config(
        project_path=project_path,
        config_list=['config', 'augs', 'model/sequence', 'model/feature_extractor', 'inference', 'postprocessor'],
        run_type='inference',
        model='sequence',
        use_command_line=False,
        preset="deg_f"
    )

    cfg.sequence.weights = r"G:\LBN\Maternal_auto_classification_infer\models\260328_173902_sequence_train\lightning_checkpoints\epoch=13-step=8399.ckpt"

    cfg.inference.directory_list = dirs_to_infer
    cfg.inference.overwrite = True

    cfg.postprocessor.min_bout_length = 10
    cfg.postprocessor.min_bout_per_behavior = [0, 10, 10, 5, 1, 2, 5, 1, 2, 3]

    cfg.compute.num_workers=4
    cfg.compute.batch_size=4

    sequence_inference(cfg)
