# Clasificación automática de comportamientos maternos (LBN vs CONT)

- Autor: Santiago Holguin — [holguinsanty@gmail.com](mailto:holguinsanty@gmail.com)
- Repositorio: <https://github.com/HOLGUINsantiago/automatic-Bh_maternalDetection>

Clasificación **multi-etiqueta por frame** de 10 comportamientos maternos en vídeos de ratonas,
comparando la condición **LBN** (*Limited Bedding and Nesting*, estrés) con **CONT** (control),
y análisis biológico posterior (R) de los etogramas resultantes.

> **Pipeline vigente: [`behavior_trainer/`](behavior_trainer/).**
> Los proyectos DeepEthogram (`Maternal_auto_classification_*`) se mantienen porque contienen los
> **datos, splits y el flow generator** que usa `behavior_trainer`, pero sus scripts de entrenamiento
> son la generación anterior.

---

## 1. Estado actual y fiabilidad por clase

### Modelo vigente (desde diciembre 2026): V-JEPA 2 fine-tuneado

**V-JEPA 2 ViT-L fine-tuneado** (últimos 12 de 24 bloques + cabeza de *attentive pooling*, clips de
16×2 frames a 256 px) **+ cabeza temporal Transformer + posprocesado de bouts** ajustado en val.
Se entrena y se ejecuta en el DGX (sección 4.1). Informes:
[`compare_vjepa2l_ft_e4.md`](behavior_trainer/results/compare_vjepa2l_ft_e4.md) (mAP) y
[`condition_bias_report_vjft_post.md`](behavior_trainer/results/condition_bias_report_vjft_post.md) (sesgo).

mAP calculado igual para los dos modelos, juntando los frames de todos los vídeos del conjunto:

| Clase | Campeón anterior test → V-JEPA ft | Campeón anterior held-out → V-JEPA ft | Sesgo LBN vs CONT (V-JEPA ft + posprocesado, test) |
|---|---|---|---|
| Onnest | 0.995 → **0.998** | 0.955 → **0.966** | Ninguno en % tiempo ni duración de bouts |
| Offnest | 0.993 → **0.999** | 0.935 → **0.973** | Ninguno en % tiempo; duración media de bout sobreestimada en LBN |
| ABN | 0.895 → 0.890 | 0.881 → **0.899** | Ninguno significativo (IC amplio) |
| Eat_drink | 0.961 → **0.993** | 0.627 → **0.672** | Ninguno en test (el campeón: +11 pts en LBN) |
| Selfgrooming | 0.727 → **0.816** | 0.154 → **0.436** | % tiempo ok; duración media de bout infraestimada en LBN |
| Build | 0.707 → **0.813** | 0.108 → **0.608** | Ninguno (el campeón invertía el signo) |
| Groomingpups | 0.376 → **0.675** | 0.021 → 0.039 | +3 pts en LBN; no fiable en cages nuevas |
| Carryingpups | 0.002 → 0.001 | 0.001 → 0.010 | No usar |
| Kicking | n/a | n/a | No usar |
| **Media** | 0.707 → **0.773** | 0.460 → **0.575** | |

- El **posprocesado de bouts** (suavizado + relleno de huecos + duración mínima por clase, ajustado en
  val) reduce el error en bouts/min de 1,29 a 0,38 en test y de 2,47 a 0,52 en held-out, sin cambiar el
  % de tiempo. Corrige la fragmentación que invertía el efecto LBN/CONT en número de bouts.
- Las fusiones con el campeón (promedio o cabeza conjunta) no mejoran al V-JEPA solo
  ([`compare_fusion_vjepa2l_ft_e4_heldout.md`](behavior_trainer/results/compare_fusion_vjepa2l_ft_e4_heldout.md)).
- Held-out son solo 5 cages (2 CONT, 3 LBN): sirve como señal, no como prueba.

### Modelo anterior: campeón R(2+1)D (referencia)

Modelo campeón: **R(2+1)D 3D (augmentation `versatile`) + cabeza temporal Transformer**
(`SEQ_r2plus1d_versatile`). Sigue disponible con `predict --engine champion` y corre en el portátil.
Métrica principal: **mAP** (sin umbral); los umbrales se ajustan en validación, nunca en test.

La columna **Sesgo LBN vs CONT** sale de [`condition_bias_report.md`](behavior_trainer/results/condition_bias_report.md).
Indica si el error del modelo es distinto según la condición, lo que deformaría la comparación biológica
aunque el mAP sea alto. (Los mAP held-out de esta tabla son medias por vídeo; no son comparables con la
tabla de arriba, que junta frames.)

| Clase | mAP test (in-dist) | mAP held-out (cages C4) | Sesgo LBN vs CONT (% tiempo, test) | Uso para comparar LBN vs CONT |
|---|---|---|---|---|
| Onnest | 0.995 | 0.977 | Ninguno (error < 1 pt en ambas) | ✅ Fiable |
| Offnest | 0.993 | 0.644 | Ninguno en test · sobreestimado en held-out | ✅ Fiable en cohortes conocidas · ⚠️ recalibrar en nuevas |
| ABN | 0.895 | 0.790 | Infraestimado, más en CONT | ⚠️ Con calibración |
| Eat_drink | 0.961 | 0.724 | **+10 pts solo en LBN**: borra la diferencia real (CONT come más) | ❌ No usar para LBN vs CONT sin corregir |
| Selfgrooming | 0.727 | 0.773 | Infraestimado en LBN: el efecto LBN > CONT sale reducido | ⚠️ Solo la dirección, no el tamaño |
| Build | 0.707 | 0.614 | Bajo en CONT, alto en LBN: invierte el signo | ❌ No usar para LBN vs CONT |
| Groomingpups | 0.376 | 0.075 | No detecta lo que pasa en LBN | ❌ No fiable |
| Carryingpups | 0.002 | 0.001 | — | ❌ No usar, anotar manualmente |
| Kicking | n/a | n/a | — | ❌ No usar (~292 frames de entrenamiento) |

- **mAP medio (sin background):** 0.707 in-dist · 0.711 con ensemble por clase · **0.575 en held-out OOD**.
- **Lo que limita ahora son los datos, no la arquitectura**: las clases frecuentes están saturadas y las
  raras necesitan más anotación (ver [`calib_realistic.md`](behavior_trainer/results/calib_realistic.md)).
- **Generalización a cohortes nuevas**: la distribución de scores se desplaza. Antes de sacar
  conclusiones biológicas sobre una cohorte nueva:
  - calibrar los umbrales sin etiquetas (`auto_calibrate`),
  - o anotar unos **~100–200 frames aleatorios**, que recuperan ~98–99 % del F1 óptimo en las clases no raras.

Informes detallados en [`behavior_trainer/results/`](behavior_trainer/results/):

| Informe | Contenido |
|---|---|
| `eatfix_vs_champion_verdict.md` | Comparación de cabezas temporales |
| `ensemble_report.md` | Ensemble por clase |
| `heldout_report_*.md` | Generalización OOD |
| `autocalib_report_*.md`, `calib_*.md` | Calibración |
| `condition_bias_report.md` | Sesgo del modelo entre condiciones (LBN vs CONT) |

---

## 2. Mapa del repositorio

| Ruta | Estado | Qué es |
|---|---|---|
| [`behavior_trainer/`](behavior_trainer/) | **Vigente** | Framework propio (Lightning 2 + Hydra + timm + Optuna). Entrenamiento, evaluación honesta, cabezas temporales, calibración, web GUI. |
| `Maternal_auto_classification_train_deepethogram/` | **Datos vigentes** / scripts legado | `DATA/` (vídeos + etiquetas), `SPLITS/split_*.yaml` y el flow generator `models/260401_184909_flow_generator_train` que usa `behavior_trainer`. Sus scripts (`train_fe_two_phase.py`, `complexTraining_FE.py`…) son el pipeline DeepEthogram anterior; `complexTraining_FE.py` es también el que genera los splits estratificados. |
| `heldout_test/` | Vigente | Cohorte 4 (cages nuevos `C4-*`) para la evaluación OOD. |
| `Maternal_auto_classification_TS7_deepethogram/` | Legado | Proyecto DeepEthogram de inferencia sobre vídeos nuevos (TS7). Lo usan `utils/validation/`. |
| `Maternal_auto_classification_infer/` | Legado | Copia de inferencia por lotes (FE + secuencia). |
| `modeles/` | Archivo | Runs DeepEthogram de 2025 (no versionados). |
| `analyse_humaine_resultats/` | Resultados | Comparación modelo DeepEthogram vs anotación humana. |
| `maternal_analysis/`, `juvenile_analysis/`, `VAR_maternal/`, [`results_analysis.Rmd`](results_analysis.Rmd) | Vigente | Análisis biológico en R (VAR, change-points, CONT vs LBN). |
| `maternal_data/`, `pups_data/` | Datos | Datos de madres y crías (juveniles, adolescentes, adultos). |
| `classes/`, `utils/`, `scripts/`, `training_data_conversion/` | Utilidades | Conversión de anotaciones, recorte de vídeos, conteos, splits, validación manual. |
| [`todo.sh`](todo.sh) | Legado | Comandos de referencia del pipeline DeepEthogram en dos fases. |

### Qué no está en git
Vídeos, pesos (`*.pt`, `*.ckpt`), cachés de features (`*.npz`), CSV, runs de entrenamiento y
salidas de Hydra están en `.gitignore`. **Solo existen en el disco local** (~280 GB): haz copia de
seguridad de ellos por separado.

### Rutas absolutas (a revisar si mueves el proyecto)
El código asume que el proyecto vive en `G:/LBN`. Si cambia de disco o de máquina, actualiza:

- `behavior_trainer/configs/data/maternal.yaml`, `maternal_expanded.yaml` y `heldout.yaml`
  (`data_path`, `split_file`, `flow_checkpoint`).
- `behavior_trainer/src/behavior_trainer/webapp/app.py` (`DATA_ROOTS`).
- Los scripts de informe de `behavior_trainer/src/behavior_trainer/` (`heldout_eval.py`,
  `build_ensemble.py`, `auto_calibrate.py`, `final_compare.py`…), que tienen `ROOT`/`REPORT` fijos.
- Los `project_config.yaml` de los proyectos DeepEthogram y [`todo.sh`](todo.sh), que todavía apunta a `E:/LBN`.

---

## 3. Instalación

Se usan **dos entornos conda separados**, que no deben mezclarse.

### 3.1 `behavior` — pipeline vigente
```bash
cd behavior_trainer
conda env create -f environment.yml     # Python 3.10, torch 2.x, CUDA 12.1
conda activate behavior
pip install -e .
```
**Si conda o pip fallan con `CERTIFICATE_VERIFY_FAILED`** (red que inspecciona HTTPS), pip puede usar
los certificados de Windows con `--use-feature=truststore`. Esta es la alternativa que funciona en este PC:
un venv que reutiliza el torch del Python base de Anaconda.
```powershell
python -m venv --system-site-packages $HOME\.venvs\lbn-behavior
$py = "$HOME\.venvs\lbn-behavior\Scripts\python.exe"
& $py -m pip install --use-feature=truststore "lightning>=2.2" "kornia>=0.7" "hydra-core>=1.3" tensorboard h5py fastapi uvicorn
& $py -m pip install --no-deps --no-build-isolation -e behavior_trainer
```

### 3.2 `deg` — DeepEthogram (solo para el pipeline legado o la GUI de anotación)
Requiere CUDA 11.x y conda.
```bash
conda create --name deg python=3.7
conda activate deg
conda install -c conda-forge pyside2=5.15.6
pip install torch==1.10.2+cu113 torchvision==0.11.3+cu113 torchaudio==0.10.2 -f https://download.pytorch.org/whl/cu113/torch_stable.html
pip install tensorboard==2.11.2 pytorch-lightning==1.5.10
pip install deepethogram
deepethogram      # lanza la GUI
```
No instales Jupyter ni paquetes extra en `deg`: rompe DeepEthogram.

Los modelos preentrenados no están en el repositorio; se envían bajo petición al autor.

---

## 4. Uso del pipeline vigente (`behavior_trainer`)

Todos los comandos se ejecutan desde `behavior_trainer/` con `conda activate behavior`.
Detalle completo en [`behavior_trainer/README.md`](behavior_trainer/README.md).

### 4.1 Predecir vídeos nuevos (sin anotar)

**Con el modelo vigente (V-JEPA fine-tuneado), en el DGX:** copia los vídeos al DGX y lanza

```bash
ssh dgx
cd ~/santiago/LBN/behavior_trainer
VIDEOS=~/santiago/LBN/videos_nuevos OUT=~/santiago/LBN/predictions/cohorte5 sbatch scripts/dgx/predict.sbatch
```

- Usa los checkpoints de `results/checkpoints/vjepa2l_ft_e4/` y `temporal_vjepa2l_ft_e4_transformer/`,
  los umbrales `results/vjepa_ft_thresholds.json` y el posprocesado `results/postprocess_vjepa2l_ft_e4.json`.
- Unos 15–20 s por vídeo de 1 min en una A100. Verificado: idéntico al pipeline de evaluación
  (Δ máx. 0,0002 en probabilidad).
- Entorno del DGX: `~/santiago/LBN/env` (aislado del `~/.local` de la cuenta compartida; usa siempre
  `PYTHONNOUSERSITE=1`, como hacen los scripts de `scripts/dgx/`).
- Las salidas son las mismas que con el modelo anterior (abajo).

**Con el modelo anterior (campeón R(2+1)D), en el portátil:**
```bash
python -m behavior_trainer.predict --engine champion --videos "G:/LBN/Videos_supp_cohorte_4_1hour" --out predictions/cohorte4
```
- **Entrada:** carpetas (búsqueda recursiva) o ficheros `.mp4`/`.avi`. Los `.avi` brutos se leen
  directamente, sin convertirlos, y los frames corruptos se rellenan.
- **Salida por vídeo:**
  - `<video>_predictions.csv`: 0/1 por frame y clase;
  - `<video>_probs.csv`: probabilidades;
  - un `.npz` con los logits.
- **Salida del lote:**
  - `summary.csv`: por vídeo y clase, % de tiempo, bouts y duración media, con la condición y la
    cage extraídas del nombre;
  - `run_info.json`: modelo, umbrales y ajustes usados.
- **Umbrales:** `--thresholds val` (por defecto, umbrales de validación), `fixed` o `auto`. `auto`
  calibra sin etiquetas sobre **todos los vídeos juntos**. Nunca lo lances por condición: igualaría
  las tasas de LBN y CONT.
- Cambiar de umbrales tarda segundos, porque reutiliza los logits guardados.
- **Verificado:** da las mismas predicciones que el pipeline de evaluación (Δ máx. 1e-4 en logit).
- **Velocidad:** unos 45 frames/s en una RTX 3070 Ti, es decir, unos 40 min por vídeo de 1 h.

### 4.2 Sesgo del modelo entre condiciones
```bash
python -m behavior_trainer.condition_bias      # -> results/condition_bias_report.md
```
Compara, en los vídeos anotados de test y held-out, la diferencia LBN − CONT real con la que da el modelo.
Repítelo con cada modelo nuevo antes de usarlo para sacar conclusiones biológicas.

### 4.3 Reproducir el campeón
Estos comandos se reconstruyeron a partir de los overrides de Hydra guardados en `outputs/`.

```bash
# 1) Backbone 3D (etapa 1)
python -m behavior_trainer.train model=clip3d_r2plus1d augmentation=versatile run_name=clip3d_versatile \
    resume=false trainer.batch_size=4 trainer.max_epochs=20 trainer.patience=6 \
    data.samples_per_epoch=12000 data.eval_stride=25 data.test_stride=4 trainer.precision=16-mixed

# 2) Cachear logits por frame
python -m behavior_trainer.extract_features model=clip3d_r2plus1d augmentation=versatile \
    ckpt_path=results/checkpoints/clip3d_versatile/best_versatile.ckpt out_name=r2plus1d_versatile

# 3) Cabeza temporal (etapa 2)
python -m behavior_trainer.train_temporal --config-name config_temporal \
    feat_name=r2plus1d_versatile temporal.kind=transformer

# 4) Predicciones finales (backbone + secuencia)
python -m behavior_trainer.apply_temporal src_feat=r2plus1d_versatile out_feat=SEQ_r2plus1d_versatile \
    ckpt=results/checkpoints/temporal_r2plus1d_versatile_transformer/last.ckpt
```

### 4.4 Evaluar, calibrar y comparar
```bash
python -m behavior_trainer.heldout_eval feat=SEQ_heldout_champion            # métricas OOD
python -m behavior_trainer.auto_calibrate feat=SEQ_heldout_champion train_feat=r2plus1d_versatile
python -m behavior_trainer.build_ensemble                                     # ensemble por clase (selección en val)
python -m behavior_trainer.compare                                            # leaderboard (results/runs.sqlite)
```

### 4.5 Revisar visualmente
```bash
python -m behavior_trainer.webapp.app      # http://127.0.0.1:8000 — vídeo + etograma predicho vs real
```

---

## 5. Datos

- 10 clases:
  - `background`, `Onnest`, `Offnest`, `ABN`, `Carryingpups`, `Selfgrooming`,
  - `Eat_drink`, `Kicking`, `Groomingpups`, `Build`.
- Son **multi-etiqueta**: un frame puede tener varias clases a la vez, por eso los porcentajes suman más de 100 %.
- Split de referencia `split_7`:

| Split | Vídeos | CONT | LBN |
|---|---|---|---|
| train | 630 | 264 | 366 |
| val | 126 | 60 | 66 |
| test | 84 | 35 | 49 |

- Desbalance en train (frames):

| Clase | Frames | % de los 1,13 M |
|---|---|---|
| Onnest | 703 k | 62 % |
| Offnest | 423 k | 38 % |
| Eat_drink | 257 k | 23 % |
| ABN | 258 k | 23 % |
| Selfgrooming | 77 k | 7 % |
| Build | 59 k | 5 % |
| Groomingpups | 32 k | 3 % |
| Carryingpups | 9,7 k | 0,9 % |
| Kicking | 292 | 0,03 % |

- Distribuciones completas:
  - [`CLASS_DISTRIBUTION.md`](CLASS_DISTRIBUTION.md) y [`BEHAVIOUR_DISTRIBUTION.md`](BEHAVIOUR_DISTRIBUTION.md),
  - generadas por [`scripts/`](scripts/).

---

## 6. Pipeline legado: DeepEthogram en dos fases

Fue la generación anterior al framework propio. Se conserva como referencia y como base de comparación;
el campeón de `behavior_trainer` la supera.

- **Fase A, warm-up balanceado** (`train_fe_two_phase.py`):
  - se construye un split temporal con todos los vídeos que contienen clases raras y una fracción
    de los comunes (`--phase-a-nonrare-ratio`, `--phase-a-min-train-videos`);
  - se entrena el feature extractor con pérdida y oversampling sesgados hacia las clases raras;
  - el early stopping es propio (`SafeValEarlyStopping`).
- **Fase B, fine-tuning**:
  - se parte del mejor checkpoint de A, seleccionado por `f1_class_mean_nobg`;
  - se reentrena sobre el split real con una receta más conservadora para recuperar calibración.
- **`--strict-split`** impide que DeepEthogram reasigne vídeos entre train, val y test.
- **Secuencia** (`train_sequence_from_fe_run.py`): inferencia del feature extractor y entrenamiento de
  la red secuencial encima.
- **Evaluación**:
  - `evaluate_final_split_test.py` y `evaluate_sequence_final_split_test.py`;
  - `report_honest_metrics.py` da mAP/AUROC con umbrales ajustados en validación.
  - Resultado: FE honesto con mAP ≈ 0.69 en test.

Los comandos exactos usados están en [`todo.sh`](todo.sh). Para inferir con DeepEthogram:
1. Copia los modelos (flow, FE y secuencia) en `models/` del proyecto de inferencia.
2. Ajusta sus rutas en la configuración.
3. Usa `infering.py` si hay muchos vídeos; si son pocos, basta con la GUI.
