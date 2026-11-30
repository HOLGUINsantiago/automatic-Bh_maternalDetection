# Cuantos frames anotados para calibrar (held-out OOD, macro-F1 sobre Onnest,Offnest,ABN,Selfgrooming,Eat_drink,Build)
total frames held-out: 13773 | videos: 31

- Fijo 0.5: **0.561**
- Auto (label-free): **0.639**
- Oraculo (umbral en TODO el held-out, techo): **0.718**

## A) Frame-aleatorio (optimista: frames correlacionados)
| frames calib | macro-F1 (media±std) | % del oraculo |
|---|---|---|
| 50 | 0.672 ± 0.023 | 94% |
| 100 | 0.698 ± 0.009 | 97% |
| 200 | 0.705 ± 0.009 | 98% |
| 500 | 0.709 ± 0.004 | 99% |
| 1000 | 0.713 ± 0.004 | 99% |
| 2000 | 0.715 ± 0.002 | 100% |
| 4000 | 0.716 ± 0.003 | 100% |

## B) Video-disjunto (realista: calibrar en M videos, medir en los otros)
| videos calib (~frames) | macro-F1 (media±std) | % del oraculo |
|---|---|---|
| 1 (~444) | 0.596 ± 0.047 | 83% |
| 2 (~888) | 0.619 ± 0.033 | 86% |
| 3 (~1332) | 0.614 ± 0.042 | 86% |
| 5 (~2221) | 0.626 ± 0.036 | 87% |
| 8 (~3554) | 0.624 ± 0.036 | 87% |
| 12 (~5331) | 0.646 ± 0.034 | 90% |

## Soporte por clase en held-out (positivos disponibles)
| clase | frames+ | prior train |
|---|---|---|
| Onnest | 9672 | 0.597 |
| Offnest | 3173 | 0.404 |
| ABN | 4388 | 0.238 |
| Carryingpups | 5 | 0.003 |
| Selfgrooming | 2273 | 0.069 |
| Eat_drink | 2016 | 0.250 |
| Kicking | 0 | 0.000 |
| Groomingpups | 552 | 0.027 |
| Build | 640 | 0.042 |