# Held-out OOD (cages nuevos C4-*): SEQ_heldout_champion_bn
31 videos, 13773 frames

| clase | support(frames) | mAP OOD | in-dist | Δ | AUROC | prec@.5 | rec@.5 |
|---|---|---|---|---|---|---|---|
| Onnest | 9672 | 0.965 | 0.995 | -0.030 | 0.922 | 0.952 | 0.798 |
| Offnest | 3173 | 0.480 | 0.993 | -0.513 | 0.846 | 0.502 | 0.875 |
| ABN | 4388 | 0.876 | 0.895 | -0.019 | 0.908 | 1.000 | 0.008 |
| Carryingpups | 5 | 0.014 | - | - | 0.970 | 0.000 | 0.000 |
| Selfgrooming | 2273 | 0.453 | 0.727 | -0.274 | 0.833 | 0.618 | 0.047 |
| Eat_drink | 2016 | 0.684 | 0.961 | -0.277 | 0.939 | 0.529 | 0.919 |
| Kicking | 0 | n/a | - | - | n/a | - | - |
| Groomingpups | 552 | 0.057 | 0.376 | -0.319 | 0.684 | 0.000 | 0.000 |
| Build | 640 | 0.664 | 0.707 | -0.043 | 0.947 | 0.717 | 0.573 |

**mAP medio OOD (clases con soporte): 0.524**  (in-dist campeon ~0.707)

Nota: clases sin soporte en held-out = no evaluables aqui. La caida OOD vs in-dist mide generalizacion a cages nuevos.