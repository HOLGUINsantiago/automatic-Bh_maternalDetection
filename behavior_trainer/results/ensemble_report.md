# Ensemble por-clase (seleccion por VAL mAP, honesto)

| clase | fuente elegida | val mAP |
|---|---|---|
| Onnest | CH_transf | 0.997 |
| Offnest | CH_transf | 0.994 |
| ABN | CH_mstcn | 0.926 |
| Carryingpups | CH_transf | 0.306 |
| Selfgrooming | CH_transf | 0.576 |
| Eat_drink | CH_mstcn | 0.992 |
| Kicking | CH_transf | 0.026 |
| Groomingpups | CH_transf | 0.227 |
| Build | CH_transf | 0.518 |

## Test mAP: ensemble vs campeon (CH_transf)

| clase | Campeon | Ensemble | Δ |
|---|---|---|---|
| Onnest | 0.995 | 0.995 | +0.000 |
| Offnest | 0.993 | 0.993 | +0.000 |
| ABN | 0.895 | 0.911 | +0.016 |
| Carryingpups | 0.002 | 0.002 | +0.000 |
| Selfgrooming | 0.727 | 0.727 | +0.000 |
| Eat_drink | 0.961 | 0.979 | +0.018 |
| Groomingpups | 0.376 | 0.376 | +0.000 |
| Build | 0.707 | 0.707 | +0.000 |

**mAP medio (nobg): Campeon 0.707 | Ensemble 0.711 | Δ +0.004**