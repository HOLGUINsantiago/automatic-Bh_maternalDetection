# ¿Distorsiona el modelo la comparación LBN vs CONT?

Para cada medida: efecto real (anotación) = media LBN − media CONT; efecto del modelo = lo mismo con las predicciones. **Distorsión = efecto modelo − efecto real**, con IC 95 % bootstrap sobre vídeos. ⚠️ = el IC excluye 0 (el modelo cambia la diferencia entre condiciones); 🔄 = el modelo invierte el signo del efecto.

Los vídeos de una misma cage no son independientes, así que con pocas cages el IC es optimista.

## SEQ_vjepa2l_ft_e4:test

Umbrales: val (SEQ_vjepa2l_ft_e4). Posprocesado de bouts: results/postprocess_vjepa2l_ft_e4.json. CONT: 35 vídeos / 6 cages, LBN: 34 vídeos / 7 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 1.00 | 1.00 | 0.99 | 0.99 |
| Offnest | reliable (recalibrate on new cohorts) | 1.00 | 1.00 | 0.99 | 0.99 |
| ABN | underestimated; use with calibration | 0.88 | 0.91 | 0.67 | 0.79 |
| Carryingpups | do not use | – | 0.00 | – | 0.00 |
| Selfgrooming | underestimated in LBN (shrinks the LBN>CONT effect) | 0.68 | 0.85 | 0.26 | 0.64 |
| Eat_drink | BIASED by condition: overestimated in LBN (hides LBN<CONT) | 1.00 | 0.99 | 0.94 | 0.88 |
| Kicking | do not use | – | – | – | – |
| Groomingpups | NOT reliable | 0.00 | 0.68 | 0.00 | 0.64 |
| Build | BIASED by condition (under in CONT, over in LBN) | 0.81 | 0.82 | 0.74 | 0.73 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.32 | 57.25 | 5.93 | 5.02 | -0.91 [-2.62, 0.49] |  |
| Offnest | 48.65 | 42.78 | -5.87 | -4.65 | 1.21 [-0.02, 2.81] |  |
| ABN | 14.20 | 25.47 | 11.27 | 14.94 | 3.68 [-8.38, 16.34] |  |
| Carryingpups | 0.00 | 0.05 | 0.05 | 0.04 | -0.01 [-0.13, 0.09] |  |
| Selfgrooming | 3.74 | 17.40 | 13.66 | 8.07 | -5.59 [-13.09, 1.50] |  |
| Eat_drink | 39.23 | 28.68 | -10.54 | -6.60 | 3.94 [-2.84, 10.60] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.04 | 5.58 | 5.54 | 8.81 | 3.27 [0.64, 6.44] | ⚠️ |
| Build | 7.43 | 3.74 | -3.69 | -1.05 | 2.64 [-0.21, 6.02] |  |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.64 | 1.04 | 0.41 | 0.14 | -0.27 [-0.47, -0.09] | ⚠️ |
| Offnest | 0.61 | 0.87 | 0.25 | 0.04 | -0.21 [-0.39, -0.06] | ⚠️ |
| ABN | 0.14 | 0.27 | 0.13 | 0.19 | 0.06 [-0.09, 0.21] |  |
| Carryingpups | 0.00 | 0.06 | 0.06 | 0.06 | 0.00 [-0.12, 0.15] |  |
| Selfgrooming | 0.25 | 0.45 | 0.20 | 0.43 | 0.23 [-0.24, 0.72] |  |
| Eat_drink | 0.53 | 0.81 | 0.27 | 0.12 | -0.16 [-0.56, 0.21] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.03 | 0.18 | 0.15 | 2.97 | 2.82 [1.10, 4.87] | ⚠️ |
| Build | 0.50 | 0.66 | 0.16 | 0.07 | -0.09 [-0.45, 0.25] |  |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.23 | 38.20 | -13.03 | -7.57 | 1.08 [-3.99, 5.96] |  |
| Offnest | 49.36 | 37.31 | -12.05 | -4.85 | 9.75 [3.84, 15.92] | ⚠️ |
| ABN | 60.91 | 56.90 | -4.00 | 3.82 | 10.43 [-7.87, 31.10] |  🔄 |
| Carryingpups | – | 0.53 | – | – | – [–, –] |  |
| Selfgrooming | 12.82 | 33.71 | 20.89 | 8.23 | -21.81 [-41.09, -5.19] | ⚠️ |
| Eat_drink | 46.47 | 29.30 | -17.17 | -8.44 | 4.18 [-6.51, 15.81] |  |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | 0.80 | 21.96 | 21.16 | – | – [–, –] |  |
| Build | 9.66 | 2.61 | -7.05 | -6.24 | 1.07 [-13.02, 11.51] |  |

## SEQ_vjepa2l_ft_e4_heldout:all

Umbrales: val (SEQ_vjepa2l_ft_e4). Posprocesado de bouts: results/postprocess_vjepa2l_ft_e4.json. CONT: 7 vídeos / 2 cages, LBN: 26 vídeos / 3 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 0.99 | 0.97 | 0.94 | 0.92 |
| Offnest | reliable (recalibrate on new cohorts) | 0.83 | 0.98 | 0.62 | 0.97 |
| ABN | underestimated; use with calibration | 0.90 | 0.91 | 0.68 | 0.81 |
| Carryingpups | do not use | – | 0.01 | – | 0.00 |
| Selfgrooming | underestimated in LBN (shrinks the LBN>CONT effect) | 0.37 | 0.44 | 0.00 | 0.56 |
| Eat_drink | BIASED by condition: overestimated in LBN (hides LBN<CONT) | 0.06 | 0.69 | 0.08 | 0.78 |
| Kicking | do not use | – | – | – | – |
| Groomingpups | NOT reliable | – | 0.04 | – | 0.05 |
| Build | BIASED by condition (under in CONT, over in LBN) | 0.99 | 0.42 | 0.89 | 0.44 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 66.47 | 68.07 | 1.60 | 7.74 | 6.14 [-6.44, 21.11] |  |
| Offnest | 19.25 | 27.81 | 8.56 | -7.21 | -15.77 [-44.91, 7.22] |  🔄 |
| ABN | 41.23 | 28.49 | -12.74 | 0.60 | 13.34 [-9.40, 43.35] |  🔄 |
| Carryingpups | 0.00 | 0.04 | 0.04 | 0.25 | 0.21 [0.00, 0.63] |  |
| Selfgrooming | 3.42 | 18.84 | 15.42 | 10.25 | -5.17 [-12.87, 3.12] |  |
| Eat_drink | 2.17 | 20.83 | 18.66 | -5.06 | -23.72 [-55.59, 5.61] |  🔄 |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.00 | 4.77 | 4.77 | 1.12 | -3.65 [-9.55, 0.75] |  |
| Build | 4.30 | 4.39 | 0.10 | -1.53 | -1.62 [-3.96, 0.41] |  🔄 |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.88 | 1.45 | 0.58 | 0.66 | 0.08 [-0.30, 0.45] |  |
| Offnest | 0.44 | 0.98 | 0.55 | 0.29 | -0.26 [-1.00, 0.45] |  |
| ABN | 0.58 | 0.44 | -0.14 | -0.26 | -0.12 [-0.59, 0.35] |  |
| Carryingpups | 0.00 | 0.04 | 0.04 | 0.39 | 0.35 [0.00, 1.06] |  |
| Selfgrooming | 0.29 | 0.59 | 0.29 | 0.40 | 0.11 [-0.43, 0.61] |  |
| Eat_drink | 0.58 | 1.31 | 0.73 | 0.36 | -0.37 [-1.12, 0.32] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.00 | 0.35 | 0.35 | 0.97 | 0.62 [-0.27, 1.98] |  |
| Build | 0.15 | 0.93 | 0.79 | 0.27 | -0.52 [-1.01, -0.10] | ⚠️ |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 45.49 | 40.32 | -5.17 | -0.86 | 5.18 [-4.95, 17.64] |  |
| Offnest | 25.20 | 25.40 | 0.20 | 13.53 | 25.68 [-21.89, 84.05] |  |
| ABN | 47.91 | 41.96 | -5.95 | 17.21 | 15.85 [-10.94, 46.07] |  🔄 |
| Carryingpups | – | 0.67 | – | – | – [–, –] |  |
| Selfgrooming | 7.00 | 21.31 | 14.31 | – | – [–, –] |  |
| Eat_drink | 2.23 | 12.29 | 10.05 | -4.21 | -3.40 [-50.32, 46.53] |  🔄 |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | – | 8.98 | – | – | – [–, –] |  |
| Build | 17.60 | 3.56 | -14.04 | -6.77 | 6.24 [–, –] |  |
