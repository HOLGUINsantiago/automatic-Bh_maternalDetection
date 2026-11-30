# ¿Distorsiona el modelo la comparación LBN vs CONT?

Para cada medida: efecto real (anotación) = media LBN − media CONT; efecto del modelo = lo mismo con las predicciones. **Distorsión = efecto modelo − efecto real**, con IC 95 % bootstrap sobre vídeos. ⚠️ = el IC excluye 0 (el modelo cambia la diferencia entre condiciones); 🔄 = el modelo invierte el signo del efecto.

Los vídeos de una misma cage no son independientes, así que con pocas cages el IC es optimista.

## SEQ_r2plus1d_versatile:test

Umbrales: val (SEQ_r2plus1d_versatile). CONT: 35 vídeos / 6 cages, LBN: 34 vídeos / 7 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 0.98 | 1.00 | 0.93 | 0.99 |
| Offnest | reliable (recalibrate on new cohorts) | 0.99 | 1.00 | 0.93 | 0.98 |
| ABN | reliable with calibration | 0.93 | 0.91 | 0.64 | 0.78 |
| Carryingpups | do not use | – | 0.00 | – | 0.00 |
| Selfgrooming | use with caution | 0.33 | 0.82 | 0.25 | 0.63 |
| Eat_drink | reliable (recalibrate on new cohorts) | 0.99 | 0.95 | 0.95 | 0.85 |
| Kicking | do not use | – | – | – | – |
| Groomingpups | NOT reliable | 0.00 | 0.38 | 0.00 | 0.21 |
| Build | use with caution | 0.75 | 0.75 | 0.62 | 0.70 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.32 | 57.25 | 5.93 | 6.19 | 0.27 [-7.05, 7.99] |  |
| Offnest | 48.65 | 42.78 | -5.87 | -5.00 | 0.87 [-6.85, 8.79] |  |
| ABN | 14.20 | 25.47 | 11.27 | 14.77 | 3.50 [-9.44, 15.47] |  |
| Carryingpups | 0.00 | 0.05 | 0.05 | 0.05 | 0.00 [-0.13, 0.15] |  |
| Selfgrooming | 3.74 | 17.40 | 13.66 | 8.19 | -5.47 [-14.07, 2.21] |  |
| Eat_drink | 39.23 | 28.68 | -10.54 | 0.49 | 11.03 [3.55, 19.90] | ⚠️ 🔄 |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.04 | 5.58 | 5.54 | 2.03 | -3.51 [-10.43, 0.64] |  |
| Build | 7.43 | 3.74 | -3.69 | 0.81 | 4.50 [1.08, 8.82] | ⚠️ 🔄 |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.64 | 1.04 | 0.41 | -0.32 | -0.73 [-2.32, 0.39] |  🔄 |
| Offnest | 0.61 | 0.87 | 0.25 | -0.38 | -0.63 [-2.11, 0.64] |  🔄 |
| ABN | 0.14 | 0.27 | 0.13 | 0.65 | 0.52 [-1.30, 2.45] |  |
| Carryingpups | 0.00 | 0.06 | 0.06 | 0.15 | 0.09 [-0.12, 0.42] |  |
| Selfgrooming | 0.25 | 0.45 | 0.20 | 2.25 | 2.05 [-0.06, 4.86] |  |
| Eat_drink | 0.53 | 0.81 | 0.27 | -1.04 | -1.31 [-5.04, 1.26] |  🔄 |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.03 | 0.18 | 0.15 | 1.75 | 1.60 [0.29, 3.51] | ⚠️ |
| Build | 0.50 | 0.66 | 0.16 | 0.42 | 0.26 [-1.60, 2.12] |  |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.23 | 38.20 | -13.03 | -6.77 | -0.90 [-9.15, 8.00] |  |
| Offnest | 49.36 | 37.31 | -12.05 | -6.29 | 8.54 [-1.71, 19.68] |  |
| ABN | 60.91 | 56.90 | -4.00 | 17.07 | 23.38 [-10.45, 52.82] |  🔄 |
| Carryingpups | – | 0.53 | – | – | – [–, –] |  |
| Selfgrooming | 12.82 | 33.71 | 20.89 | 1.57 | -23.12 [-38.27, -8.16] | ⚠️ |
| Eat_drink | 46.47 | 29.30 | -17.17 | -3.16 | 7.73 [-0.78, 18.30] |  |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | 0.80 | 21.96 | 21.16 | – | – [–, –] |  |
| Build | 9.66 | 2.61 | -7.05 | -0.91 | 5.92 [2.98, 8.37] | ⚠️ |

## SEQ_heldout_champion:all

Umbrales: val (SEQ_r2plus1d_versatile). CONT: 7 vídeos / 2 cages, LBN: 26 vídeos / 3 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 0.90 | 0.96 | 0.80 | 0.90 |
| Offnest | reliable (recalibrate on new cohorts) | 0.41 | 0.94 | 0.20 | 0.94 |
| ABN | reliable with calibration | 0.98 | 0.87 | 0.33 | 0.12 |
| Carryingpups | do not use | – | 0.00 | – | 0.00 |
| Selfgrooming | use with caution | 0.41 | 0.15 | 0.05 | 0.21 |
| Eat_drink | reliable (recalibrate on new cohorts) | 0.04 | 0.64 | 0.10 | 0.76 |
| Kicking | do not use | – | – | – | – |
| Groomingpups | NOT reliable | – | 0.02 | – | 0.00 |
| Build | use with caution | 0.99 | 0.09 | 0.65 | 0.17 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 66.47 | 68.07 | 1.60 | -14.28 | -15.89 [-53.67, 16.09] |  🔄 |
| Offnest | 19.25 | 27.81 | 8.56 | 14.22 | 5.66 [-36.76, 50.82] |  |
| ABN | 41.23 | 28.49 | -12.74 | -0.29 | 12.45 [-18.66, 45.12] |  |
| Carryingpups | 0.00 | 0.04 | 0.04 | 1.29 | 1.25 [-0.07, 3.73] |  |
| Selfgrooming | 3.42 | 18.84 | 15.42 | 6.22 | -9.20 [-20.45, 1.02] |  |
| Eat_drink | 2.17 | 20.83 | 18.66 | 13.13 | -5.53 [-34.60, 16.00] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.00 | 4.77 | 4.77 | 0.00 | -4.77 [-10.55, -0.61] | ⚠️ |
| Build | 4.30 | 4.39 | 0.10 | 2.71 | 2.62 [-2.21, 8.34] |  |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.88 | 1.45 | 0.58 | -1.35 | -1.93 [-9.43, 3.58] |  🔄 |
| Offnest | 0.44 | 0.98 | 0.55 | -1.44 | -1.99 [-8.51, 2.78] |  🔄 |
| ABN | 0.58 | 0.44 | -0.14 | -5.34 | -5.19 [-20.82, 3.81] |  |
| Carryingpups | 0.00 | 0.04 | 0.04 | 1.30 | 1.26 [-0.05, 3.47] |  |
| Selfgrooming | 0.29 | 0.59 | 0.29 | 2.76 | 2.47 [-0.01, 5.42] |  |
| Eat_drink | 0.58 | 1.31 | 0.73 | 0.44 | -0.29 [-4.74, 3.75] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.00 | 0.35 | 0.35 | 0.00 | -0.35 [-0.70, -0.08] | ⚠️ |
| Build | 0.15 | 0.93 | 0.79 | 1.16 | 0.37 [-3.95, 3.95] |  |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 45.49 | 40.32 | -5.17 | -6.52 | -2.95 [-33.12, 25.99] |  |
| Offnest | 25.20 | 25.40 | 0.20 | 11.44 | 22.81 [–, –] |  |
| ABN | 47.91 | 41.96 | -5.95 | 9.96 | 24.00 [–, –] |  🔄 |
| Carryingpups | – | 0.67 | – | – | – [–, –] |  |
| Selfgrooming | 7.00 | 21.31 | 14.31 | 0.90 | -14.25 [–, –] |  |
| Eat_drink | 2.23 | 12.29 | 10.05 | -0.68 | 0.14 [-7.61, 9.85] |  🔄 |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | – | 8.98 | – | – | – [–, –] |  |
| Build | 17.60 | 3.56 | -14.04 | 0.20 | 13.97 [–, –] |  🔄 |
