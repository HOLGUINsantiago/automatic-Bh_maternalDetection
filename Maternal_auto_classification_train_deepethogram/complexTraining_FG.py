import os
import h5py
from deepethogram.configuration import make_config
from deepethogram.flow_generator.train import flow_generator_train
import os


def get_resume_weights(resume_run_dir, pretrained_weights):
    if not resume_run_dir:
        return pretrained_weights

    checkpoint_candidates = [
        os.path.join(resume_run_dir, 'checkpoint.pt'),
        os.path.join(resume_run_dir, 'last.ckpt'),
        os.path.join(resume_run_dir, 'lightning_checkpoints', 'last.ckpt'),
    ]

    for checkpoint in checkpoint_candidates:
        if os.path.isfile(checkpoint):
            print(f'[+] Reanudando desde checkpoint: {checkpoint}')
            return checkpoint

    print(f'[!] No se encontro checkpoint en {resume_run_dir}. Se usa pretrained.')
    return pretrained_weights


def get_completed_epochs(resume_run_dir):
    """Estimate finished epochs from previous optical flow metrics file."""
    if not resume_run_dir:
        return 0

    metrics_h5 = os.path.join(resume_run_dir, 'opticalflow_metrics.h5')
    if not os.path.isfile(metrics_h5):
        return 0

    try:
        with h5py.File(metrics_h5, 'r') as f:
            if 'train' in f and 'loss' in f['train']:
                return int(len(f['train']['loss']))
    except OSError:
        return 0

    return 0


if __name__ == '__main__':
    project_path = r"G:\LBN\Maternal_auto_classification_train_deepethogram"

    pretrained_flow_weights = (
        r"G:\LBN\Maternal_auto_classification_train_deepethogram\models\pretrained_models"
        r"\200310_174416_MotionNet_kinetics\checkpoint.pt"
    )

    # Si quieres arrancar desde cero, deja esta variable en None.
    resume_run_dir = r"G:\LBN\Maternal_auto_classification_train_deepethogram\models\260329_122523_flow_generator_train"
    extra_epochs = 130

    flow_weights = get_resume_weights(resume_run_dir, pretrained_flow_weights)
    completed_epochs = get_completed_epochs(resume_run_dir)

    cfg = make_config(
        project_path=project_path,
        config_list=['config', 'augs', 'model/flow_generator', 'train'],
        run_type='train',
        model='flow_generator',
        use_command_line=False,
        preset="deg_m"
    )

    cfg.flow_generator.weights = flow_weights

    # Si existe, reutiliza exactamente el split del run anterior para comparar de forma consistente.
    if resume_run_dir:
        split_file = os.path.join(resume_run_dir, 'split.yaml')
        if os.path.isfile(split_file):
            cfg.split.file = split_file
            cfg.split.reload = True

    # Cosine scheduler from deepethogram is not compatible with some PL versions in this environment.
    cfg.train.scheduler = 'plateau'
    cfg.train.num_epochs = completed_epochs + extra_epochs
    cfg.train.steps_per_epoch.train = 300
    cfg.train.steps_per_epoch.val = 300
    cfg.train.steps_per_epoch.test = 50

    print(
        f'[i] Modo resume de DeepEthogram: warm-start desde pesos. '
        f'El contador de epoch reinicia en 0 en un nuevo run dir.'
    )
    print(f'[i] Epocas detectadas en run previo: {completed_epochs}')
    print(f'[i] Epocas extra solicitadas: {extra_epochs}')
    print(f'[i] num_epochs configurado para este run: {cfg.train.num_epochs}')

    flow_generator_train(cfg)
