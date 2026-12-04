# ¿Distorsiona el modelo la comparación LBN vs CONT?

Para cada medida: efecto real (anotación) = media LBN − media CONT; efecto del modelo = lo mismo con las predicciones. **Distorsión = efecto modelo − efecto real**, con IC 95 % bootstrap sobre vídeos. ⚠️ = el IC excluye 0 (el modelo cambia la diferencia entre condiciones); 🔄 = el modelo invierte el signo del efecto.

Los vídeos de una misma cage no son independientes, así que con pocas cages el IC es optimista.

## SEQ_vjepa2l_ft_e4:test

Umbrales: val (SEQ_r2plus1d_versatile). CONT: 35 vídeos / 6 cages, LBN: 34 vídeos / 7 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 1.00 | 1.00 | 0.98 | 0.99 |
| Offnest | reliable (recalibrate on new cohorts) | 1.00 | 1.00 | 0.99 | 0.99 |
| ABN | underestimated; use with calibration | 0.88 | 0.91 | 0.69 | 0.79 |
| Carryingpups | do not use | – | 0.00 | – | 0.00 |
| Selfgrooming | underestimated in LBN (shrinks the LBN>CONT effect) | 0.68 | 0.85 | 0.58 | 0.75 |
| Eat_drink | BIASED by condition: overestimated in LBN (hides LBN<CONT) | 1.00 | 0.99 | 0.97 | 0.91 |
| Kicking | do not use | – | – | – | – |
| Groomingpups | NOT reliable | 0.00 | 0.68 | 0.00 | 0.64 |
| Build | BIASED by condition (under in CONT, over in LBN) | 0.81 | 0.82 | 0.71 | 0.74 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.32 | 57.25 | 5.93 | 5.50 | -0.43 [-2.11, 1.28] |  |
| Offnest | 48.65 | 42.78 | -5.87 | -4.81 | 1.05 [-0.09, 2.53] |  |
| ABN | 14.20 | 25.47 | 11.27 | 14.50 | 3.23 [-8.72, 15.29] |  |
| Carryingpups | 0.00 | 0.05 | 0.05 | 0.04 | -0.01 [-0.13, 0.09] |  |
| Selfgrooming | 3.74 | 17.40 | 13.66 | 9.16 | -4.50 [-10.09, 0.86] |  |
| Eat_drink | 39.23 | 28.68 | -10.54 | -6.92 | 3.62 [-0.80, 8.50] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.04 | 5.58 | 5.54 | 8.81 | 3.27 [0.64, 6.44] | ⚠️ |
| Build | 7.43 | 3.74 | -3.69 | -2.64 | 1.05 [-2.58, 4.48] |  |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.64 | 1.04 | 0.41 | -0.66 | -1.06 [-2.18, -0.21] | ⚠️ 🔄 |
| Offnest | 0.61 | 0.87 | 0.25 | -0.55 | -0.80 [-1.64, -0.15] | ⚠️ 🔄 |
| ABN | 0.14 | 0.27 | 0.13 | 0.02 | -0.11 [-2.69, 2.33] |  |
| Carryingpups | 0.00 | 0.06 | 0.06 | 0.06 | 0.00 [-0.12, 0.15] |  |
| Selfgrooming | 0.25 | 0.45 | 0.20 | 0.79 | 0.59 [-1.16, 2.39] |  |
| Eat_drink | 0.53 | 0.81 | 0.27 | 0.54 | 0.27 [-1.58, 2.03] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.03 | 0.18 | 0.15 | 2.97 | 2.82 [1.10, 4.87] | ⚠️ |
| Build | 0.50 | 0.66 | 0.16 | -1.29 | -1.45 [-3.00, -0.22] | ⚠️ 🔄 |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 51.23 | 38.20 | -13.03 | -0.60 | 8.06 [1.12, 15.64] | ⚠️ |
| Offnest | 49.36 | 37.31 | -12.05 | -3.07 | 6.78 [-1.01, 14.84] |  |
| ABN | 60.91 | 56.90 | -4.00 | 14.02 | 32.98 [3.49, 57.61] | ⚠️ 🔄 |
| Carryingpups | – | 0.53 | – | – | – [–, –] |  |
| Selfgrooming | 12.82 | 33.71 | 20.89 | 3.43 | -25.78 [-42.36, -9.05] | ⚠️ |
| Eat_drink | 46.47 | 29.30 | -17.17 | -14.16 | -3.30 [-10.03, 2.99] |  |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | 0.80 | 21.96 | 21.16 | – | – [–, –] |  |
| Build | 9.66 | 2.61 | -7.05 | 0.25 | 6.37 [2.37, 11.60] | ⚠️ 🔄 |

## SEQ_vjepa2l_ft_e4_heldout:all

Umbrales: val (SEQ_r2plus1d_versatile). CONT: 7 vídeos / 2 cages, LBN: 26 vídeos / 3 cages

### Calidad por frame según condición

| clase | fiabilidad | mAP CONT | mAP LBN | F1 CONT | F1 LBN |
|---|---|---|---|---|---|
| Onnest | reliable | 0.99 | 0.97 | 0.93 | 0.92 |
| Offnest | reliable (recalibrate on new cohorts) | 0.83 | 0.98 | 0.62 | 0.96 |
| ABN | underestimated; use with calibration | 0.90 | 0.91 | 0.67 | 0.79 |
| Carryingpups | do not use | – | 0.01 | – | 0.00 |
| Selfgrooming | underestimated in LBN (shrinks the LBN>CONT effect) | 0.37 | 0.44 | 0.19 | 0.56 |
| Eat_drink | BIASED by condition: overestimated in LBN (hides LBN<CONT) | 0.06 | 0.69 | 0.14 | 0.77 |
| Kicking | do not use | – | – | – | – |
| Groomingpups | NOT reliable | – | 0.04 | – | 0.05 |
| Build | BIASED by condition (under in CONT, over in LBN) | 0.99 | 0.42 | 0.72 | 0.37 |

### % tiempo

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 66.47 | 68.07 | 1.60 | 7.73 | 6.12 [-7.04, 21.99] |  |
| Offnest | 19.25 | 27.81 | 8.56 | -8.11 | -16.68 [-45.95, 6.37] |  🔄 |
| ABN | 41.23 | 28.49 | -12.74 | 0.02 | 12.76 [-10.57, 42.96] |  🔄 |
| Carryingpups | 0.00 | 0.04 | 0.04 | 0.25 | 0.21 [0.00, 0.63] |  |
| Selfgrooming | 3.42 | 18.84 | 15.42 | 13.06 | -2.36 [-8.60, 4.44] |  |
| Eat_drink | 2.17 | 20.83 | 18.66 | 0.24 | -18.42 [-46.47, 2.65] |  |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.00 | 4.77 | 4.77 | 1.12 | -3.65 [-9.55, 0.75] |  |
| Build | 4.30 | 4.39 | 0.10 | -1.56 | -1.66 [-8.12, 2.63] |  🔄 |

### bouts/min

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 0.88 | 1.45 | 0.58 | 1.91 | 1.33 [-1.59, 4.20] |  |
| Offnest | 0.44 | 0.98 | 0.55 | 2.09 | 1.54 [-1.76, 4.56] |  |
| ABN | 0.58 | 0.44 | -0.14 | -1.91 | -1.77 [-9.83, 3.16] |  |
| Carryingpups | 0.00 | 0.04 | 0.04 | 0.39 | 0.35 [0.00, 1.06] |  |
| Selfgrooming | 0.29 | 0.59 | 0.29 | 2.87 | 2.58 [0.46, 4.49] | ⚠️ |
| Eat_drink | 0.58 | 1.31 | 0.73 | -1.84 | -2.56 [-11.69, 3.39] |  🔄 |
| Kicking | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 [0.00, 0.00] |  |
| Groomingpups | 0.00 | 0.35 | 0.35 | 0.97 | 0.62 [-0.27, 1.98] |  |
| Build | 0.15 | 0.93 | 0.79 | -0.14 | -0.93 [-5.79, 2.19] |  🔄 |

### duración media bout (s)

| clase | CONT real | LBN real | efecto real | efecto modelo | distorsión [IC95] | |
|---|---|---|---|---|---|---|
| Onnest | 45.49 | 40.32 | -5.17 | -1.06 | 6.59 [-9.85, 25.62] |  |
| Offnest | 25.20 | 25.40 | 0.20 | -15.67 | -12.26 [-39.90, 14.46] |  🔄 |
| ABN | 47.91 | 41.96 | -5.95 | -10.64 | -8.62 [-30.50, 12.73] |  |
| Carryingpups | – | 0.67 | – | – | – [–, –] |  |
| Selfgrooming | 7.00 | 21.31 | 14.31 | 1.54 | -10.16 [–, –] |  |
| Eat_drink | 2.23 | 12.29 | 10.05 | -14.34 | -4.00 [-8.76, 1.84] |  🔄 |
| Kicking | – | – | – | – | – [–, –] |  |
| Groomingpups | – | 8.98 | – | – | – [–, –] |  |
| Build | 17.60 | 3.56 | -14.04 | 0.16 | 13.55 [–, –] |  🔄 |
