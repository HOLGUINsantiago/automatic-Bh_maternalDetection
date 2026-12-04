# ¿Distorsiona el modelo la comparación LBN vs CONT?

Para cada medida: efecto real (anotación) = media LBN − media CONT; efecto del modelo = lo mismo con las predicciones. **Distorsión = efecto modelo − efecto real**, con IC 95 % bootstrap sobre vídeos. ⚠️ = el IC excluye 0 (el modelo cambia la diferencia entre condiciones); 🔄 = el modelo invierte el signo del efecto.

Los vídeos de una misma cage no son independientes, así que con pocas cages el IC es optimista.

## SEQ_vjepa2l_ft_e4:test

Umbrales: val (SEQ_vjepa2l_ft_e4). Posprocesado de bouts: results/postprocess_vjepa2l_ft_e4_v2.json. CONT: 35 vídeos / 6 cages, LBN: 34 vídeos / 7 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 1.00 | 1.00 | 0.98 | 0.99 |
| Offnest | reliable (recalibrate on new cohorts) | 1.00 | 1.00 | 0.98 | 0.99 |
| ABN | underestimated; use with calibration | 0.88 | 0.91 | 0.67 | 0.80 |
| Carryingpups | do not use | – | 0.00 | – | 0.00 |
| Selfgrooming | underestimated in LBN (shrinks the LBN>CONT effect) | 0.68 | 0.85 | 0.42 | 0.70 |
| Eat_drink | BIASED by condition: overestimated in LBN (hides LBN<CONT) | 1.00 | 0.99 | 0.98 | 0.92 |
| Kicking | do not use | – | – | – | – |
| Groomingpups | NOT reliable | 0.00 | 0.68 | 0.00 | 0.73 |
| Build | BIASED by condition (under in CONT, over in LBN) | 0.81 | 0.82 | 0.74 | 0.73 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.32 | 57.25 | 5.93 | 5.19 | -0.74 [-2.45, 0.85] |  |
| Offnest | 48.65 | 42.78 | -5.87 | -4.59 | 1.28 [-0.04, 3.03] |  |
| ABN | 14.20 | 25.47 | 11.27 | 13.61 | 2.34 [-10.14, 14.91] |  |
| Carryingpups | 0.00 | 0.05 | 0.05 | 0.04 | -0.01 [-0.13, 0.09] |  |
| Selfgrooming | 3.74 | 17.40 | 13.66 | 8.93 | -4.73 [-11.18, 1.31] |  |
| Eat_drink | 39.23 | 28.68 | -10.54 | -6.63 | 3.91 [-0.16, 8.87] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.04 | 5.58 | 5.54 | 6.18 | 0.64 [-0.72, 2.42] |  |
| Build | 7.43 | 3.74 | -3.69 | -1.05 | 2.64 [-0.21, 6.02] |  |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.64 | 1.04 | 0.41 | 0.09 | -0.32 [-0.54, -0.14] | ⚠️ |
| Offnest | 0.61 | 0.87 | 0.25 | -0.01 | -0.26 [-0.50, -0.07] | ⚠️ 🔄 |
| ABN | 0.14 | 0.27 | 0.13 | 0.22 | 0.09 [-0.08, 0.26] |  |
| Carryingpups | 0.00 | 0.06 | 0.06 | 0.06 | 0.00 [-0.12, 0.15] |  |
| Selfgrooming | 0.25 | 0.45 | 0.20 | 0.53 | 0.33 [-0.23, 0.96] |  |
| Eat_drink | 0.53 | 0.81 | 0.27 | 0.54 | 0.27 [-0.06, 0.62] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.03 | 0.18 | 0.15 | 0.33 | 0.18 [0.03, 0.39] | ⚠️ |
| Build | 0.50 | 0.66 | 0.16 | 0.07 | -0.09 [-0.45, 0.25] |  |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.23 | 38.20 | -13.03 | -5.60 | 3.05 [-0.33, 7.94] |  |
| Offnest | 49.36 | 37.31 | -12.05 | -7.59 | 9.08 [3.93, 15.16] | ⚠️ |
| ABN | 60.91 | 56.90 | -4.00 | 2.51 | 5.12 [-17.36, 27.88] |  🔄 |
| Carryingpups | – | 0.53 | – | – | – [–, –] |  |
| Selfgrooming | 12.82 | 33.71 | 20.89 | 6.70 | -18.09 [-36.46, -0.98] | ⚠️ |
| Eat_drink | 46.47 | 29.30 | -17.17 | -19.80 | -2.68 [-8.59, 2.81] |  |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | 0.80 | 21.96 | 21.16 | – | – [–, –] |  |
| Build | 9.66 | 2.61 | -7.05 | -6.24 | 1.07 [-13.02, 11.51] |  |

## SEQ_vjepa2l_ft_e4_heldout:all

Umbrales: val (SEQ_vjepa2l_ft_e4). Posprocesado de bouts: results/postprocess_vjepa2l_ft_e4_v2.json. CONT: 7 vídeos / 2 cages, LBN: 26 vídeos / 3 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 0.99 | 0.97 | 0.94 | 0.92 |
| Offnest | reliable (recalibrate on new cohorts) | 0.83 | 0.98 | 0.64 | 0.96 |
| ABN | underestimated; use with calibration | 0.90 | 0.91 | 0.61 | 0.79 |
| Carryingpups | do not use | – | 0.01 | – | 0.00 |
| Selfgrooming | underestimated in LBN (shrinks the LBN>CONT effect) | 0.37 | 0.44 | 0.00 | 0.56 |
| Eat_drink | BIASED by condition: overestimated in LBN (hides LBN<CONT) | 0.06 | 0.69 | 0.13 | 0.77 |
| Kicking | do not use | – | – | – | – |
| Groomingpups | NOT reliable | – | 0.04 | – | 0.00 |
| Build | BIASED by condition (under in CONT, over in LBN) | 0.99 | 0.42 | 0.89 | 0.44 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 66.47 | 68.07 | 1.60 | 7.79 | 6.18 [-7.03, 22.23] |  |
| Offnest | 19.25 | 27.81 | 8.56 | -9.44 | -18.00 [-47.03, 3.23] |  🔄 |
| ABN | 41.23 | 28.49 | -12.74 | 1.85 | 14.58 [-10.85, 45.01] |  🔄 |
| Carryingpups | 0.00 | 0.04 | 0.04 | 0.25 | 0.21 [0.00, 0.63] |  |
| Selfgrooming | 3.42 | 18.84 | 15.42 | 10.44 | -4.98 [-12.55, 3.31] |  |
| Eat_drink | 2.17 | 20.83 | 18.66 | 1.55 | -17.11 [-45.57, 2.42] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.00 | 4.77 | 4.77 | 0.42 | -4.35 [-10.18, -0.04] | ⚠️ |
| Build | 4.30 | 4.39 | 0.10 | -1.53 | -1.62 [-3.96, 0.41] |  🔄 |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.88 | 1.45 | 0.58 | 0.68 | 0.10 [-0.70, 0.81] |  |
| Offnest | 0.44 | 0.98 | 0.55 | 0.70 | 0.15 [-0.49, 0.89] |  |
| ABN | 0.58 | 0.44 | -0.14 | 0.08 | 0.22 [-0.15, 0.60] |  🔄 |
| Carryingpups | 0.00 | 0.04 | 0.04 | 0.39 | 0.35 [0.00, 1.06] |  |
| Selfgrooming | 0.29 | 0.59 | 0.29 | 0.44 | 0.15 [-0.40, 0.70] |  |
| Eat_drink | 0.58 | 1.31 | 0.73 | 0.30 | -0.43 [-1.35, 0.39] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.00 | 0.35 | 0.35 | 0.04 | -0.31 [-0.66, -0.03] | ⚠️ |
| Build | 0.15 | 0.93 | 0.79 | 0.27 | -0.52 [-1.01, -0.10] | ⚠️ |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 45.49 | 40.32 | -5.17 | -2.16 | 5.06 [-6.01, 18.71] |  |
| Offnest | 25.20 | 25.40 | 0.20 | -16.33 | -7.11 [-31.70, 20.04] |  🔄 |
| ABN | 47.91 | 41.96 | -5.95 | 0.19 | -1.17 [-20.13, 15.64] |  🔄 |
| Carryingpups | – | 0.67 | – | – | – [–, –] |  |
| Selfgrooming | 7.00 | 21.31 | 14.31 | – | – [–, –] |  |
| Eat_drink | 2.23 | 12.29 | 10.05 | -5.47 | 3.84 [-5.84, 17.85] |  🔄 |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | – | 8.98 | – | – | – [–, –] |  |
| Build | 17.60 | 3.56 | -14.04 | -6.77 | 6.24 [–, –] |  |
