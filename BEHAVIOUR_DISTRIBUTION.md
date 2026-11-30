# Behaviour distribution by phase

Resumen automático de la distribución de comportamientos (clases de etiqueta) por fase de training.

CSV resumen: `behaviour_distribution_summary.csv`

## Significado de las columnas
- `phase_dir`: Nombre del directorio de la fase (phase_1 o phase_2).
- `split`: Conjunto de datos (train, val, test).
- `total_videos`: Número de videos en este split.
- `total_frames`: Número total de frames en este split.
- Columnas de comportamiento: Número de frames donde ese comportamiento está activo (valor > 0).

## phase_1_260420_191728_feature_extractor_train

### Split: `train`
- Total videos: 549
- Total frames: 981043
- Comportamientos:
  - `Onnest`: 629847 frames (64.2%)
  - `Offnest`: 351739 frames (35.9%)
  - `Eat_drink`: 212611 frames (21.7%)
  - `ABN`: 202839 frames (20.7%)
  - `Selfgrooming`: 77329 frames (7.9%)
  - `Build`: 58809 frames (6.0%)
  - `Groomingpups`: 32205 frames (3.3%)
  - `Carryingpups`: 9678 frames (1.0%)
  - `Kicking`: 292 frames (0.0%)
  - `background`: 13 frames (0.0%)

### Split: `val`
- Total videos: 126
- Total frames: 226691
- Comportamientos:
  - `Onnest`: 138941 frames (61.3%)
  - `Offnest`: 87847 frames (38.8%)
  - `Eat_drink`: 58798 frames (25.9%)
  - `ABN`: 57061 frames (25.2%)
  - `Build`: 13108 frames (5.8%)
  - `Selfgrooming`: 12579 frames (5.5%)
  - `Groomingpups`: 4909 frames (2.2%)
  - `Carryingpups`: 2523 frames (1.1%)
  - `Kicking`: 174 frames (0.1%)
  - `background`: 1 frames (0.0%)

### Split: `test`
- Total videos: 84
- Total frames: 150875
- Comportamientos:
  - `Onnest`: 90354 frames (59.9%)
  - `Offnest`: 60538 frames (40.1%)
  - `Eat_drink`: 43228 frames (28.7%)
  - `ABN`: 31697 frames (21.0%)
  - `Selfgrooming`: 15178 frames (10.1%)
  - `Build`: 8885 frames (5.9%)
  - `Groomingpups`: 5405 frames (3.6%)
  - `Carryingpups`: 1156 frames (0.8%)
  - `Kicking`: 66 frames (0.0%)
  - `background`: 25 frames (0.0%)

## phase_2_260421_050550_feature_extractor_train

### Split: `train`
- Total videos: 630
- Total frames: 1125518
- Comportamientos:
  - `Onnest`: 703176 frames (62.5%)
  - `Offnest`: 422896 frames (37.6%)
  - `ABN`: 258017 frames (22.9%)
  - `Eat_drink`: 256803 frames (22.8%)
  - `Selfgrooming`: 77329 frames (6.9%)
  - `Build`: 58809 frames (5.2%)
  - `Groomingpups`: 32205 frames (2.9%)
  - `Carryingpups`: 9678 frames (0.9%)
  - `Kicking`: 292 frames (0.0%)
  - `background`: 13 frames (0.0%)

### Split: `val`
- Total videos: 126
- Total frames: 226691
- Comportamientos:
  - `Onnest`: 138941 frames (61.3%)
  - `Offnest`: 87847 frames (38.8%)
  - `Eat_drink`: 58798 frames (25.9%)
  - `ABN`: 57061 frames (25.2%)
  - `Build`: 13108 frames (5.8%)
  - `Selfgrooming`: 12579 frames (5.5%)
  - `Groomingpups`: 4909 frames (2.2%)
  - `Carryingpups`: 2523 frames (1.1%)
  - `Kicking`: 174 frames (0.1%)
  - `background`: 1 frames (0.0%)

### Split: `test`
- Total videos: 84
- Total frames: 150875
- Comportamientos:
  - `Onnest`: 90354 frames (59.9%)
  - `Offnest`: 60538 frames (40.1%)
  - `Eat_drink`: 43228 frames (28.7%)
  - `ABN`: 31697 frames (21.0%)
  - `Selfgrooming`: 15178 frames (10.1%)
  - `Build`: 8885 frames (5.9%)
  - `Groomingpups`: 5405 frames (3.6%)
  - `Carryingpups`: 1156 frames (0.8%)
  - `Kicking`: 66 frames (0.0%)
  - `background`: 25 frames (0.0%)
