# ¿Distorsiona el modelo la comparación LBN vs CONT?

Para cada medida: efecto real (anotación) = media LBN − media CONT; efecto del modelo = lo mismo con las predicciones. **Distorsión = efecto modelo − efecto real**, con IC 95 % bootstrap sobre vídeos. ⚠️ = el IC excluye 0 (el modelo cambia la diferencia entre condiciones); 🔄 = el modelo invierte el signo del efecto.

Los vídeos de una misma cage no son independientes, así que con pocas cages el IC es optimista.

## SEQ_CAT_champ_vjepa2l_ft_e4:test

Umbrales: val (SEQ_r2plus1d_versatile). CONT: 35 vídeos / 6 cages, LBN: 34 vídeos / 7 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 1.00 | 1.00 | 0.99 | 0.99 |
| Offnest | reliable (recalibrate on new cohorts) | 1.00 | 1.00 | 0.94 | 0.98 |
| ABN | underestimated; use with calibration | 0.89 | 0.89 | 0.85 | 0.78 |
| Carryingpups | do not use | – | 0.01 | – | 0.00 |
| Selfgrooming | underestimated in LBN (shrinks the LBN>CONT effect) | 0.66 | 0.85 | 0.62 | 0.80 |
| Eat_drink | BIASED by condition: overestimated in LBN (hides LBN<CONT) | 0.99 | 0.98 | 0.96 | 0.89 |
| Kicking | do not use | – | – | – | 0.00 |
| Groomingpups | NOT reliable | 0.00 | 0.66 | 0.00 | 0.65 |
| Build | BIASED by condition (under in CONT, over in LBN) | 0.79 | 0.80 | 0.71 | 0.69 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.32 | 57.25 | 5.93 | 5.23 | -0.70 [-2.25, 0.61] |  |
| Offnest | 48.65 | 42.78 | -5.87 | -9.62 | -3.75 [-10.89, 1.59] |  |
| ABN | 14.20 | 25.47 | 11.27 | 9.41 | -1.85 [-13.50, 9.20] |  |
| Carryingpups | 0.00 | 0.05 | 0.05 | 0.07 | 0.01 [-0.11, 0.16] |  |
| Selfgrooming | 3.74 | 17.40 | 13.66 | 10.28 | -3.39 [-8.87, 1.26] |  |
| Eat_drink | 39.23 | 28.68 | -10.54 | -6.06 | 4.48 [-1.09, 10.60] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.03 | 0.03 [0.00, 0.08] |  |
| Groomingpups | 0.04 | 5.58 | 5.54 | 8.14 | 2.61 [0.53, 5.09] | ⚠️ |
| Build | 7.43 | 3.74 | -3.69 | -2.15 | 1.54 [-1.54, 4.44] |  |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.64 | 1.04 | 0.41 | -0.49 | -0.89 [-2.05, -0.09] | ⚠️ 🔄 |
| Offnest | 0.61 | 0.87 | 0.25 | -1.04 | -1.29 [-2.58, -0.25] | ⚠️ 🔄 |
| ABN | 0.14 | 0.27 | 0.13 | 0.22 | 0.09 [-1.39, 1.76] |  |
| Carryingpups | 0.00 | 0.06 | 0.06 | 0.06 | 0.00 [-0.12, 0.12] |  |
| Selfgrooming | 0.25 | 0.45 | 0.20 | -0.19 | -0.39 [-1.88, 0.94] |  🔄 |
| Eat_drink | 0.53 | 0.81 | 0.27 | -0.03 | -0.30 [-2.86, 1.90] |  🔄 |
| Kicking | 0.00 | 0.00 | 0.00 | 0.03 | 0.03 [0.00, 0.09] |  |
| Groomingpups | 0.03 | 0.18 | 0.15 | 3.12 | 2.97 [1.33, 4.84] | ⚠️ |
| Build | 0.50 | 0.66 | 0.16 | -0.73 | -0.89 [-2.70, 0.68] |  🔄 |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.23 | 38.20 | -13.03 | -2.92 | 5.73 [-0.53, 12.96] |  |
| Offnest | 49.36 | 37.31 | -12.05 | -0.29 | 4.40 [-4.52, 13.34] |  |
| ABN | 60.91 | 56.90 | -4.00 | 12.65 | 18.95 [-9.26, 50.45] |  🔄 |
| Carryingpups | – | 0.53 | – | – | – [–, –] |  |
| Selfgrooming | 12.82 | 33.71 | 20.89 | 4.09 | -23.17 [-36.83, -7.79] | ⚠️ |
| Eat_drink | 46.47 | 29.30 | -17.17 | -13.17 | -2.33 [-8.33, 3.54] |  |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | 0.80 | 21.96 | 21.16 | – | – [–, –] |  |
| Build | 9.66 | 2.61 | -7.05 | -0.96 | 5.97 [1.63, 11.33] | ⚠️ |

## SEQ_CAT_champ_vjepa2l_ft_e4_heldout:all

Umbrales: val (SEQ_r2plus1d_versatile). CONT: 7 vídeos / 2 cages, LBN: 26 vídeos / 3 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 0.99 | 0.96 | 0.93 | 0.91 |
| Offnest | reliable (recalibrate on new cohorts) | 0.72 | 0.98 | 0.51 | 0.95 |
| ABN | underestimated; use with calibration | 0.98 | 0.91 | 0.78 | 0.82 |
| Carryingpups | do not use | – | 0.00 | – | 0.00 |
| Selfgrooming | underestimated in LBN (shrinks the LBN>CONT effect) | 0.54 | 0.39 | 0.54 | 0.56 |
| Eat_drink | BIASED by condition: overestimated in LBN (hides LBN<CONT) | 0.06 | 0.70 | 0.13 | 0.78 |
| Kicking | do not use | – | – | – | 0.00 |
| Groomingpups | NOT reliable | – | 0.04 | – | 0.04 |
| Build | BIASED by condition (under in CONT, over in LBN) | 0.99 | 0.44 | 0.81 | 0.37 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 66.47 | 68.07 | 1.60 | 4.51 | 2.91 [-10.41, 17.66] |  |
| Offnest | 19.25 | 27.81 | 8.56 | -14.02 | -22.58 [-54.96, 9.71] |  🔄 |
| ABN | 41.23 | 28.49 | -12.74 | -0.73 | 12.01 [-8.26, 43.72] |  |
| Carryingpups | 0.00 | 0.04 | 0.04 | 0.41 | 0.37 [0.03, 1.00] | ⚠️ |
| Selfgrooming | 3.42 | 18.84 | 15.42 | 12.96 | -2.46 [-6.82, 1.21] |  |
| Eat_drink | 2.17 | 20.83 | 18.66 | -3.21 | -21.87 [-52.43, 3.86] |  🔄 |
| Kicking | 0.00 | 0.00 | 0.00 | 0.01 | 0.01 [0.00, 0.04] |  |
| Groomingpups | 0.00 | 4.77 | 4.77 | 0.42 | -4.35 [-10.18, -0.29] | ⚠️ |
| Build | 4.30 | 4.39 | 0.10 | 0.65 | 0.55 [-2.02, 3.08] |  |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.88 | 1.45 | 0.58 | -0.70 | -1.28 [-6.59, 2.99] |  🔄 |
| Offnest | 0.44 | 0.98 | 0.55 | 1.51 | 0.96 [-2.23, 4.38] |  |
| ABN | 0.58 | 0.44 | -0.14 | 1.90 | 2.04 [-0.14, 4.32] |  🔄 |
| Carryingpups | 0.00 | 0.04 | 0.04 | 0.61 | 0.57 [0.04, 1.51] | ⚠️ |
| Selfgrooming | 0.29 | 0.59 | 0.29 | 1.98 | 1.69 [-1.55, 4.25] |  |
| Eat_drink | 0.58 | 1.31 | 0.73 | -0.91 | -1.63 [-8.79, 3.67] |  🔄 |
| Kicking | 0.00 | 0.00 | 0.00 | 0.02 | 0.02 [0.00, 0.05] |  |
| Groomingpups | 0.00 | 0.35 | 0.35 | 0.36 | 0.01 [-0.39, 0.47] |  |
| Build | 0.15 | 0.93 | 0.79 | 1.20 | 0.42 [-2.01, 2.51] |  |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 45.49 | 40.32 | -5.17 | -0.71 | 6.86 [-10.97, 28.10] |  |
| Offnest | 25.20 | 25.40 | 0.20 | -0.83 | 15.57 [-1.07, 38.08] |  🔄 |
| ABN | 47.91 | 41.96 | -5.95 | -11.31 | -8.97 [-27.89, 10.09] |  |
| Carryingpups | – | 0.67 | – | – | – [–, –] |  |
| Selfgrooming | 7.00 | 21.31 | 14.31 | 5.03 | -5.60 [–, –] |  |
| Eat_drink | 2.23 | 12.29 | 10.05 | -9.18 | -4.28 [-9.38, 1.83] |  🔄 |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | – | 8.98 | – | – | – [–, –] |  |
| Build | 17.60 | 3.56 | -14.04 | -0.07 | 13.14 [–, –] |  |
