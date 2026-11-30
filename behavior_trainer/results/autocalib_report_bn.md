# Calibracion AUTOMATICA (label-free) sobre SEQ_heldout_champion_bn
priors de r2plus1d_versatile (train). Umbral auto = cuantil(1-prior).

| clase | prior | thr_auto | F1 fijo0.5 | F1 auto | Δ | prec fijo | prec auto | rec fijo | rec auto |
|---|---|---|---|---|---|---|---|---|---|
| Onnest | 0.597 | 0.47 | 0.868 | 0.871 | +0.003 | 0.95 | 0.95 | 0.80 | 0.81 |
| Offnest | 0.404 | 0.49 | 0.638 | 0.639 | +0.001 | 0.50 | 0.50 | 0.88 | 0.88 |
| ABN | 0.238 | 0.05 | 0.015 | 0.749 | +0.734 | 1.00 | 0.88 | 0.01 | 0.65 |
| Carryingpups | 0.003 | 0.06 | 0.000 | 0.000 | +0.000 | 0.00 | 0.00 | 0.00 | 0.00 |
| Selfgrooming | 0.069 | 0.18 | 0.087 | 0.317 | +0.230 | 0.62 | 0.54 | 0.05 | 0.22 |
| Eat_drink | 0.250 | 0.51 | 0.671 | 0.675 | +0.004 | 0.53 | 0.54 | 0.92 | 0.92 |
| Groomingpups | 0.027 | 0.03 | 0.000 | 0.009 | +0.009 | 0.00 | 0.01 | 0.00 | 0.01 |
| Build | 0.042 | 0.46 | 0.637 | 0.642 | +0.005 | 0.72 | 0.67 | 0.57 | 0.61 |

**F1 medio: fijo0.5 0.365 -> auto 0.488 (Δ +0.123)**

(mAP no cambia: es threshold-free. Esto recupera el PUNTO DE OPERACION -> etograma/bouts sanos sin etiquetas nuevas.)