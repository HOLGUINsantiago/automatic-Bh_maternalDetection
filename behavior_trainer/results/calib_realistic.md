# Calibracion REALISTA: 200 frames aleatorios calibran solo NO-RARAS
No-raras (prior>=0.05): Onnest, Offnest, ABN, Selfgrooming, Eat_drink
Raras (prior<0.05, se quedan en auto): Carryingpups, Kicking, Groomingpups, Build

Baseline no-raras -> fijo0.5: **0.576** | auto label-free: **0.670** | oraculo(no-raras): **0.756**

## N frames aleatorios -> macro-F1 NO-RARAS (raras en auto)
| frames | macro-F1 no-raras (media±std) | % oraculo |
|---|---|---|
| 50 | 0.711 ± 0.027 | 94% |
| 100 | 0.744 ± 0.008 | 98% |
| 200 | 0.747 ± 0.009 | 99% |
| 400 | 0.752 ± 0.003 | 99% |
| 800 | 0.753 ± 0.003 | 100% |

## Por clase NO-RARA con 200 frames (F1 medio sobre repeticiones)
| clase | prior | pos en 200 (~) | F1 fijo0.5 | F1 auto | F1 con 200 |
|---|---|---|---|---|---|
| Onnest | 0.597 | ~119 | 0.848 | 0.857 | 0.890 |
| Offnest | 0.404 | ~80 | 0.599 | 0.600 | 0.599 |
| ABN | 0.238 | ~47 | 0.420 | 0.757 | 0.870 |
| Selfgrooming | 0.069 | ~13 | 0.374 | 0.453 | 0.688 |
| Eat_drink | 0.250 | ~50 | 0.639 | 0.682 | 0.686 |

## Raras (se quedan en auto — su mejora necesita DATOS DE ENTRENAMIENTO)
| clase | prior | F1 auto |
|---|---|---|
| Carryingpups | 0.003 | 0.000 |
| Groomingpups | 0.027 | 0.121 |
| Build | 0.042 | 0.485 |