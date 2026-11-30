# ¿Distorsiona el modelo la comparación LBN vs CONT?

Para cada medida: efecto real (anotación) = media LBN − media CONT; efecto del modelo = lo mismo con las predicciones. **Distorsión = efecto modelo − efecto real**, con IC 95 % bootstrap sobre vídeos. ⚠️ = el IC excluye 0 (el modelo cambia la diferencia entre condiciones); 🔄 = el modelo invierte el signo del efecto.

Los vídeos de una misma cage no son independientes, así que con pocas cages el IC es optimista.

## SEQ_dinov2b_224:test

Umbrales: val (SEQ_r2plus1d_versatile). CONT: 35 vídeos / 6 cages, LBN: 34 vídeos / 7 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 0.91 | 0.99 | 0.86 | 0.88 |
| Offnest | reliable (recalibrate on new cohorts) | 0.88 | 0.96 | 0.83 | 0.81 |
| ABN | underestimated; use with calibration | 0.61 | 0.78 | 0.39 | 0.62 |
| Carryingpups | do not use | – | 0.00 | – | 0.00 |
| Selfgrooming | underestimated in LBN (shrinks the LBN>CONT effect) | 0.06 | 0.22 | 0.09 | 0.00 |
| Eat_drink | BIASED by condition: overestimated in LBN (hides LBN<CONT) | 0.88 | 0.74 | 0.81 | 0.67 |
| Kicking | do not use | – | – | – | – |
| Groomingpups | NOT reliable | 0.00 | 0.48 | 0.00 | 0.37 |
| Build | BIASED by condition (under in CONT, over in LBN) | 0.52 | 0.40 | 0.42 | 0.34 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.32 | 57.25 | 5.93 | 23.28 | 17.36 [1.92, 33.18] | ⚠️ |
| Offnest | 48.65 | 42.78 | -5.87 | -26.76 | -20.89 [-36.45, -5.15] | ⚠️ |
| ABN | 14.20 | 25.47 | 11.27 | 27.39 | 16.13 [-5.30, 37.98] |  |
| Carryingpups | 0.00 | 0.05 | 0.05 | 1.00 | 0.95 [-0.12, 2.98] |  |
| Selfgrooming | 3.74 | 17.40 | 13.66 | 3.64 | -10.02 [-26.16, 5.91] |  |
| Eat_drink | 39.23 | 28.68 | -10.54 | -16.14 | -5.60 [-20.13, 9.16] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.04 | 5.58 | 5.54 | 19.56 | 14.03 [5.20, 24.63] | ⚠️ |
| Build | 7.43 | 3.74 | -3.69 | -3.67 | 0.02 [-11.99, 12.11] |  |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.64 | 1.04 | 0.41 | 3.00 | 2.60 [-1.66, 7.07] |  |
| Offnest | 0.61 | 0.87 | 0.25 | -0.04 | -0.29 [-4.36, 3.56] |  🔄 |
| ABN | 0.14 | 0.27 | 0.13 | -0.40 | -0.53 [-2.15, 0.76] |  🔄 |
| Carryingpups | 0.00 | 0.06 | 0.06 | 1.15 | 1.09 [-0.12, 3.43] |  |
| Selfgrooming | 0.25 | 0.45 | 0.20 | 0.79 | 0.60 [-1.11, 2.69] |  |
| Eat_drink | 0.53 | 0.81 | 0.27 | 3.21 | 2.94 [-0.66, 7.30] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.03 | 0.18 | 0.15 | 6.02 | 5.87 [2.65, 9.67] | ⚠️ |
| Build | 0.50 | 0.66 | 0.16 | 0.98 | 0.82 [-2.29, 4.46] |  |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.23 | 38.20 | -13.03 | -3.04 | 7.76 [-6.53, 21.65] |  |
| Offnest | 49.36 | 37.31 | -12.05 | -18.53 | -10.41 [-24.02, 3.95] |  |
| ABN | 60.91 | 56.90 | -4.00 | 8.09 | 1.67 [-1.16, 6.76] |  🔄 |
| Carryingpups | – | 0.53 | – | – | – [–, –] |  |
| Selfgrooming | 12.82 | 33.71 | 20.89 | -2.81 | – [–, –] |  🔄 |
| Eat_drink | 46.47 | 29.30 | -17.17 | -21.68 | -1.37 [-20.61, 18.14] |  |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | 0.80 | 21.96 | 21.16 | – | – [–, –] |  |
| Build | 9.66 | 2.61 | -7.05 | -14.19 | 1.76 [-28.27, 31.79] |  |

## SEQ_dinov2b_224_heldout:all

Umbrales: val (SEQ_r2plus1d_versatile). CONT: 7 vídeos / 2 cages, LBN: 26 vídeos / 3 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 0.93 | 0.92 | 0.75 | 0.72 |
| Offnest | reliable (recalibrate on new cohorts) | 0.22 | 0.97 | 0.50 | 0.82 |
| ABN | underestimated; use with calibration | 0.76 | 0.62 | 0.69 | 0.61 |
| Carryingpups | do not use | – | 0.00 | – | 0.00 |
| Selfgrooming | underestimated in LBN (shrinks the LBN>CONT effect) | 0.18 | 0.03 | 0.24 | 0.00 |
| Eat_drink | BIASED by condition: overestimated in LBN (hides LBN<CONT) | 0.03 | 0.86 | 0.00 | 0.53 |
| Kicking | do not use | – | – | – | – |
| Groomingpups | NOT reliable | – | 0.05 | – | 0.01 |
| Build | BIASED by condition (under in CONT, over in LBN) | 0.18 | 0.01 | 0.26 | 0.02 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 66.47 | 68.07 | 1.60 | 30.77 | 29.16 [-7.88, 65.22] |  |
| Offnest | 19.25 | 27.81 | 8.56 | -41.88 | -50.44 [-84.96, -16.98] | ⚠️ 🔄 |
| ABN | 41.23 | 28.49 | -12.74 | 23.05 | 35.78 [-7.25, 73.73] |  🔄 |
| Carryingpups | 0.00 | 0.04 | 0.04 | 0.00 | -0.04 [-0.13, 0.00] |  |
| Selfgrooming | 3.42 | 18.84 | 15.42 | -22.79 | -38.22 [-65.48, -14.79] | ⚠️ 🔄 |
| Eat_drink | 2.17 | 20.83 | 18.66 | -21.98 | -40.64 [-75.69, -10.28] | ⚠️ 🔄 |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.00 | 4.77 | 4.77 | 1.64 | -3.13 [-9.32, 1.69] |  |
| Build | 4.30 | 4.39 | 0.10 | -6.03 | -6.12 [-39.43, 21.63] |  🔄 |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.88 | 1.45 | 0.58 | -2.68 | -3.26 [-12.27, 4.43] |  🔄 |
| Offnest | 0.44 | 0.98 | 0.55 | 3.56 | 3.01 [-0.28, 6.34] |  |
| ABN | 0.58 | 0.44 | -0.14 | -1.81 | -1.67 [-8.70, 3.12] |  |
| Carryingpups | 0.00 | 0.04 | 0.04 | 0.00 | -0.04 [-0.12, 0.00] |  |
| Selfgrooming | 0.29 | 0.59 | 0.29 | -1.78 | -2.08 [-6.06, 0.44] |  🔄 |
| Eat_drink | 0.58 | 1.31 | 0.73 | 0.75 | 0.03 [-4.52, 4.14] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.00 | 0.35 | 0.35 | 2.41 | 2.06 [-0.15, 5.51] |  |
| Build | 0.15 | 0.93 | 0.79 | 0.82 | 0.03 [-4.14, 3.82] |  |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 45.49 | 40.32 | -5.17 | 10.30 | 12.92 [-3.86, 33.47] |  🔄 |
| Offnest | 25.20 | 25.40 | 0.20 | -37.02 | -11.46 [-25.38, 1.29] |  🔄 |
| ABN | 47.91 | 41.96 | -5.95 | 9.03 | 22.03 [6.22, 39.71] | ⚠️ 🔄 |
| Carryingpups | – | 0.67 | – | – | – [–, –] |  |
| Selfgrooming | 7.00 | 21.31 | 14.31 | -30.32 | -24.15 [-46.72, -1.58] | ⚠️ 🔄 |
| Eat_drink | 2.23 | 12.29 | 10.05 | -20.35 | -10.46 [–, –] |  🔄 |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | – | 8.98 | – | – | – [–, –] |  |
| Build | 17.60 | 3.56 | -14.04 | -15.98 | -35.59 [–, –] |  |
