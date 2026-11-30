# Veredicto FINAL (4-way): cabezas temporales — Campeón vs Fix (test, 69 videos)

Comparación de mAP por clase de las 4 cabezas temporales sobre logits:
- **CH·transf**  = SEQ_r2plus1d_versatile           (campeón RGB-3D + transformer)
- **CH·mstcn**   = SEQ_r2plus1d_versatile_mstcn      (campeón + MS-TCN smooth)
- **FIX·transf** = SEQ_eatfix_threestream            (three-stream+flujo+hardneg + transformer)
- **FIX·mstcn**  = SEQ_eatfix_threestream_mstcn       (three-stream + MS-TCN smooth)

| clase | CH·transf | CH·mstcn | FIX·transf | FIX·mstcn |
|---|---|---|---|---|
| Onnest | 0.995 | 0.993 | 0.991 | 0.992 |
| Offnest | 0.993 | 0.992 | 0.990 | 0.992 |
| ABN | 0.895 | 0.911 | 0.703 | 0.806 |
| Carryingpups | 0.002 | 0.002 | 0.006 | 0.001 |
| Selfgrooming | 0.727 | 0.721 | 0.751 | 0.740 |
| Eat_drink | 0.961 | 0.979 | 0.920 | 0.967 |
| Groomingpups | 0.376 | 0.234 | 0.334 | **0.567** |
| Build | **0.707** | 0.507 | 0.517 | 0.523 |
| **MEDIA (nobg)** | **0.707** | 0.667 | 0.651 | **0.699** |

## Conclusiones
- **Mejor modelo global: Campeón·transformer (0.707).** Sigue siendo el pick por mAP medio.
- **Fix·MS-TCN (0.699) casi empata** y es el ÚNICO que resuelve **Groomingpups (0.567** vs 0.23-0.38).
- **Interacción backbone×cabeza**: campeón prefiere transformer; fix prefiere MS-TCN. El transformer del fix
  destruye Groomingpups (0.753 backbone -> 0.334); el MS-TCN lo recupera (0.567).
- **Eat_drink**: en mAP gana Campeón·MS-TCN (0.979). La ventaja real del fix en eat_drink es en
  **falsos positivos de deployment** (cerca-de-comida) medidos por bouts/FP, no en mAP agregado.
- **Build/ABN**: gana el campeón claramente.

## Recomendación
- Mantener **Campeón·transformer** como modelo principal (mejor global).
- El **fix aporta específicamente en Groomingpups** (+0.19 sobre el mejor del campeón) y en robustez de
  eat_drink en video real. Candidato a **ensemble por-clase** o a un fix v2 que no regrese Build/ABN.
- Ningún modelo domina en todo -> la mejor jugada probablemente es **selección/ensemble por-clase**.
