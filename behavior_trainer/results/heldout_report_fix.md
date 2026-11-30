# Held-out OOD (cages nuevos C4-*): SEQ_heldout_fix
31 videos, 13773 frames

| clase | support(frames) | mAP OOD | in-dist | Δ | AUROC | prec@.5 | rec@.5 |
|---|---|---|---|---|---|---|---|
| Onnest | 9672 | 0.977 | 0.995 | -0.018 | 0.951 | 0.914 | 0.949 |
| Offnest | 3173 | 0.644 | 0.993 | -0.349 | 0.873 | 0.614 | 0.736 |
| ABN | 4388 | 0.790 | 0.895 | -0.105 | 0.850 | 0.986 | 0.281 |
| Carryingpups | 5 | 0.001 | - | - | 0.849 | 0.000 | 0.000 |
| Selfgrooming | 2273 | 0.773 | 0.727 | +0.046 | 0.924 | 0.943 | 0.371 |
| Eat_drink | 2016 | 0.724 | 0.961 | -0.237 | 0.926 | 0.701 | 0.450 |
| Kicking | 0 | n/a | - | - | n/a | - | - |
| Groomingpups | 552 | 0.075 | 0.376 | -0.301 | 0.616 | 0.000 | 0.000 |
| Build | 640 | 0.614 | 0.707 | -0.093 | 0.923 | 0.712 | 0.519 |

**mAP medio OOD (clases con soporte): 0.575**  (in-dist campeon ~0.707)

Nota: clases sin soporte en held-out = no evaluables aqui. La caida OOD vs in-dist mide generalizacion a cages nuevos.