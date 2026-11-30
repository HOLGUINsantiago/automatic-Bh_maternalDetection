# Calibracion AUTOMATICA (label-free) sobre SEQ_heldout_fix
priors de eatfix_threestream (train). Umbral auto = cuantil(1-prior).

| clase | prior | thr_auto | F1 fijo0.5 | F1 auto | Δ | prec fijo | prec auto | rec fijo | rec auto |
|---|---|---|---|---|---|---|---|---|---|
| Onnest | 0.597 | 0.66 | 0.931 | 0.875 | -0.055 | 0.91 | 0.95 | 0.95 | 0.81 |
| Offnest | 0.404 | 0.37 | 0.669 | 0.645 | -0.025 | 0.61 | 0.51 | 0.74 | 0.89 |
| ABN | 0.238 | 0.07 | 0.437 | 0.690 | +0.253 | 0.99 | 0.81 | 0.28 | 0.60 |
| Carryingpups | 0.003 | 0.01 | 0.000 | 0.000 | +0.000 | 0.00 | 0.00 | 0.00 | 0.00 |
| Selfgrooming | 0.069 | 0.47 | 0.532 | 0.555 | +0.023 | 0.94 | 0.94 | 0.37 | 0.39 |
| Eat_drink | 0.250 | 0.13 | 0.548 | 0.634 | +0.086 | 0.70 | 0.50 | 0.45 | 0.86 |
| Groomingpups | 0.027 | 0.01 | 0.000 | 0.147 | +0.147 | 0.00 | 0.18 | 0.00 | 0.12 |
| Build | 0.042 | 0.42 | 0.600 | 0.631 | +0.030 | 0.71 | 0.66 | 0.52 | 0.60 |

**F1 medio: fijo0.5 0.465 -> auto 0.522 (Δ +0.057)**

(mAP no cambia: es threshold-free. Esto recupera el PUNTO DE OPERACION -> etograma/bouts sanos sin etiquetas nuevas.)