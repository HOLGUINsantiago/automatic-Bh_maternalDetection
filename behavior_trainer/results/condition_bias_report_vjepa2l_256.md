# ¿Distorsiona el modelo la comparación LBN vs CONT?

Para cada medida: efecto real (anotación) = media LBN − media CONT; efecto del modelo = lo mismo con las predicciones. **Distorsión = efecto modelo − efecto real**, con IC 95 % bootstrap sobre vídeos. ⚠️ = el IC excluye 0 (el modelo cambia la diferencia entre condiciones); 🔄 = el modelo invierte el signo del efecto.

Los vídeos de una misma cage no son independientes, así que con pocas cages el IC es optimista.

## SEQ_vjepa2l_256:test

Umbrales: val (SEQ_r2plus1d_versatile). CONT: 35 vídeos / 6 cages, LBN: 34 vídeos / 7 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 0.99 | 1.00 | 0.96 | 0.99 |
| Offnest | reliable (recalibrate on new cohorts) | 0.99 | 1.00 | 0.95 | 0.99 |
| ABN | underestimated; use with calibration | 0.75 | 0.85 | 0.60 | 0.84 |
| Carryingpups | do not use | – | 0.01 | – | 0.00 |
| Selfgrooming | underestimated in LBN (shrinks the LBN>CONT effect) | 0.10 | 0.63 | 0.17 | 0.62 |
| Eat_drink | BIASED by condition: overestimated in LBN (hides LBN<CONT) | 0.93 | 0.87 | 0.86 | 0.85 |
| Kicking | do not use | – | – | – | – |
| Groomingpups | NOT reliable | 0.00 | 0.29 | 0.00 | 0.40 |
| Build | BIASED by condition (under in CONT, over in LBN) | 0.54 | 0.72 | 0.59 | 0.68 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.32 | 57.25 | 5.93 | 6.95 | 1.03 [-1.47, 4.16] |  |
| Offnest | 48.65 | 42.78 | -5.87 | -7.16 | -1.29 [-5.23, 1.46] |  |
| ABN | 14.20 | 25.47 | 11.27 | 10.52 | -0.74 [-14.50, 12.74] |  |
| Carryingpups | 0.00 | 0.05 | 0.05 | 0.43 | 0.38 [-0.12, 1.29] |  |
| Selfgrooming | 3.74 | 17.40 | 13.66 | 12.61 | -1.06 [-11.54, 9.36] |  |
| Eat_drink | 39.23 | 28.68 | -10.54 | -3.31 | 7.23 [-2.14, 17.36] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.04 | 5.58 | 5.54 | 22.65 | 17.11 [8.25, 27.38] | ⚠️ |
| Build | 7.43 | 3.74 | -3.69 | -1.13 | 2.56 [-2.93, 7.65] |  |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.64 | 1.04 | 0.41 | -2.39 | -2.80 [-5.74, -0.67] | ⚠️ 🔄 |
| Offnest | 0.61 | 0.87 | 0.25 | -2.69 | -2.95 [-6.26, -0.66] | ⚠️ 🔄 |
| ABN | 0.14 | 0.27 | 0.13 | 0.65 | 0.52 [-1.54, 2.68] |  |
| Carryingpups | 0.00 | 0.06 | 0.06 | 0.21 | 0.15 [-0.12, 0.59] |  |
| Selfgrooming | 0.25 | 0.45 | 0.20 | 0.51 | 0.31 [-1.73, 2.06] |  |
| Eat_drink | 0.53 | 0.81 | 0.27 | 1.41 | 1.14 [-0.77, 2.94] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.03 | 0.18 | 0.15 | 2.97 | 2.82 [1.07, 4.94] | ⚠️ |
| Build | 0.50 | 0.66 | 0.16 | -0.71 | -0.87 [-2.53, 0.49] |  🔄 |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.23 | 38.20 | -13.03 | 4.75 | 9.55 [2.17, 17.83] | ⚠️ 🔄 |
| Offnest | 49.36 | 37.31 | -12.05 | 3.42 | 10.06 [-0.63, 21.72] |  🔄 |
| ABN | 60.91 | 56.90 | -4.00 | 2.54 | 5.49 [-19.93, 34.62] |  🔄 |
| Carryingpups | – | 0.53 | – | – | – [–, –] |  |
| Selfgrooming | 12.82 | 33.71 | 20.89 | 16.23 | -17.05 [-36.83, 1.46] |  |
| Eat_drink | 46.47 | 29.30 | -17.17 | -20.54 | -7.02 [-18.21, 3.26] |  |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | 0.80 | 21.96 | 21.16 | – | – [–, –] |  |
| Build | 9.66 | 2.61 | -7.05 | -0.46 | 6.51 [1.06, 12.47] | ⚠️ |

## SEQ_vjepa2l_256_heldout:all

Umbrales: val (SEQ_r2plus1d_versatile). CONT: 7 vídeos / 2 cages, LBN: 26 vídeos / 3 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 0.92 | 0.94 | 0.83 | 0.87 |
| Offnest | reliable (recalibrate on new cohorts) | 0.38 | 0.96 | 0.54 | 0.93 |
| ABN | underestimated; use with calibration | 0.87 | 0.79 | 0.72 | 0.65 |
| Carryingpups | do not use | – | 0.01 | – | 0.00 |
| Selfgrooming | underestimated in LBN (shrinks the LBN>CONT effect) | 0.47 | 0.14 | 0.56 | 0.23 |
| Eat_drink | BIASED by condition: overestimated in LBN (hides LBN<CONT) | 0.02 | 0.68 | 0.04 | 0.75 |
| Kicking | do not use | – | – | – | – |
| Groomingpups | NOT reliable | – | 0.10 | – | 0.04 |
| Build | BIASED by condition (under in CONT, over in LBN) | 0.34 | 0.23 | 0.50 | 0.21 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 66.47 | 68.07 | 1.60 | 8.73 | 7.12 [-16.96, 37.12] |  |
| Offnest | 19.25 | 27.81 | 8.56 | -9.55 | -18.12 [-53.22, 14.90] |  🔄 |
| ABN | 41.23 | 28.49 | -12.74 | 6.72 | 19.46 [-3.69, 51.03] |  🔄 |
| Carryingpups | 0.00 | 0.04 | 0.04 | 0.00 | -0.04 [-0.13, 0.00] |  |
| Selfgrooming | 3.42 | 18.84 | 15.42 | 3.65 | -11.77 [-26.26, 0.76] |  |
| Eat_drink | 2.17 | 20.83 | 18.66 | -15.36 | -34.02 [-69.75, 2.23] |  🔄 |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.00 | 4.77 | 4.77 | 0.45 | -4.32 [-10.05, -0.31] | ⚠️ |
| Build | 4.30 | 4.39 | 0.10 | 4.64 | 4.54 [-3.39, 13.86] |  |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.88 | 1.45 | 0.58 | 0.26 | -0.31 [-5.19, 3.83] |  |
| Offnest | 0.44 | 0.98 | 0.55 | 1.82 | 1.28 [-3.75, 5.53] |  |
| ABN | 0.58 | 0.44 | -0.14 | -0.30 | -0.15 [-3.97, 2.55] |  |
| Carryingpups | 0.00 | 0.04 | 0.04 | 0.00 | -0.04 [-0.12, 0.00] |  |
| Selfgrooming | 0.29 | 0.59 | 0.29 | 0.58 | 0.28 [-3.55, 4.13] |  |
| Eat_drink | 0.58 | 1.31 | 0.73 | 3.01 | 2.28 [0.63, 4.15] | ⚠️ |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.00 | 0.35 | 0.35 | 0.63 | 0.28 [-0.47, 1.46] |  |
| Build | 0.15 | 0.93 | 0.79 | -0.24 | -1.02 [-6.28, 3.26] |  🔄 |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 45.49 | 40.32 | -5.17 | 4.73 | 8.28 [-11.30, 29.06] |  🔄 |
| Offnest | 25.20 | 25.40 | 0.20 | -10.13 | 0.14 [-11.85, 11.26] |  🔄 |
| ABN | 47.91 | 41.96 | -5.95 | 4.25 | 8.55 [-14.84, 29.97] |  🔄 |
| Carryingpups | – | 0.67 | – | – | – [–, –] |  |
| Selfgrooming | 7.00 | 21.31 | 14.31 | 3.65 | -6.24 [–, –] |  |
| Eat_drink | 2.23 | 12.29 | 10.05 | -10.75 | -13.49 [-23.59, -3.39] | ⚠️ 🔄 |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | – | 8.98 | – | – | – [–, –] |  |
| Build | 17.60 | 3.56 | -14.04 | 0.78 | 14.72 [–, –] |  🔄 |
