# Modelo ESTABLE (ensemble + gauss s3 + incertidumbre) vs campeon crudo

| metrica | Campeon crudo | Estable |
|---|---|---|
| mAP medio (nobg) | 0.707 | 0.707 |
| F1@0.5 medio | 0.552 | 0.566 |
| bouts predichos (GT=242) | 756 (3.1x) | 217 (0.90x) |

| clase | Campeon mAP | Estable mAP |
|---|---|---|
| Onnest | 0.995 | 0.995 |
| Offnest | 0.993 | 0.994 |
| ABN | 0.895 | 0.912 |
| Carryingpups | 0.002 | 0.003 |
| Selfgrooming | 0.727 | 0.767 |
| Eat_drink | 0.961 | 0.977 |
| Groomingpups | 0.376 | 0.315 |
| Build | 0.707 | 0.697 |

**Sin datos nuevos ni reentreno: -71% fragmentacion, mAP y F1 mantenidos/mejores.**