# More falls or more images of the same falls? (B6)

**Date:** 22 December 2026. **Figure:** Fig. 5e. **Data:** `../Statistical_Analysis/v9_B6_Sample_Diversity.csv`, `v9_Statistical_Comparisons.csv`.

## Answer in short
With the same number of training images, spreading them over more falls gave higher accuracy in every unit. The gain is significant per image and not significant per meteorite or fall-balanced.

## Design
- Swin, seed 42, split 1, three draws. Both arms of a draw have exactly the same number of images (2,661–2,738) and the same type mix.
- **A:** 163–210 falls with all their images. **B:** 358 falls with fewer images each.
- Both arms contain all 1,010 images of MIL 03377 (the only CO3.05 fall), so the contrast is made by the other 1,651–1,728 images.

## Results
| Level | Unit | A, % | B, % | B − A | 95% interval | Holm P | Holm P, permutation |
|---|---|---|---|---|---|---|---|
| Group | Per image | 79.6 | 81.6 | +2.0 | +0.5 to +3.4 | 0.011 | 0.009 |
| Group | Per meteorite | 80.7 | 83.0 | +2.3 | −0.1 to +5.0 | 0.14 | 0.19 |
| Group | Fall-balanced | 79.2 | 81.3 | +2.1 | −0.0 to +4.4 | 0.11 | 0.14 |
| Type | Per image | 41.3 | 45.6 | +4.2 | +1.9 to +6.8 | 0.002 | 0.001 |
| Type | Per meteorite | 48.5 | 51.6 | +3.1 | −0.2 to +6.7 | 0.14 | 0.19 |
| Type | Fall-balanced | 47.8 | 50.4 | +2.6 | −0.5 to +5.9 | 0.11 | 0.14 |

Macro-F1 of types: +0.031 per image (Holm P = 0.026), +0.020 per meteorite (Holm P = 0.47), +0.016 fall-balanced (Holm P = 0.68).

## Interpretation
- The direction agrees in all units and both levels, and supports collecting new falls before taking more images of known ones.
- The evidence is limited: one split, one seed per draw, and three draws that share the test set.
- The size of the gain applies to these budgets and this collection. It does not show that repeated images are useless.
