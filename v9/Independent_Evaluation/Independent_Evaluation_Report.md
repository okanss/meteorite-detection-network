# Independent evaluation

**Date:** 22 December 2026.

## Statement
**No independent holdout could be established.** Every recorded fall of the benchmark was used for training, validation or testing in earlier versions (`Dataset_Audit/Historical_Fall_Exposure_Audit.csv`). No new split of these data can be an untouched test. This must be stated in the manuscript and in the submission-readiness report.

What exists instead:
1. **Internal robustness:** five-fold cross-validation over all 766 falls (`../Statistical_Analysis/V9_Results_Report.md`, section 5).
2. **A small descriptive check:** 13 meteorites that NASA classified after the metadata snapshot of 10 March 2026.

## The new records
- **Material:** 33 images of 13 meteorites, 12 recorded falls (DOM 19208 and DOM 23159 count as one). Four meteorites belong to the 32 types.
- **Procedure:** masked and encoded like the benchmark, then scored once by the frozen seed-42 models, one per split (`Final_Evaluation_Protocol.md`).

| Model | Broad group right, of 13 (splits 1, 2, 3) | Type right, of 4 (splits 1, 2, 3) |
|---|---|---|
| Swin | 10, 9, 10 | 1, 2, 1 |
| Swin, balanced | 10, 10, 10 | 3, 3, 2 |

**Per meteorite: how many of the three split models name the right broad group**

| Meteorite | Classification | Broad group | Swin | Swin, balanced |
|---|---|---|---|---|
| DOM19076 | H3 Chondrite | Ordinary Chondrites | 2 of 3 | 1 of 3 |
| DOM19115 | CM2 Chondrite | Carbonaceous Chondrites | 3 of 3 | 3 of 3 |
| DOM19140 | H3 Chondrite | Ordinary Chondrites | 3 of 3 | 3 of 3 |
| DOM19154 | CO3 Chondrite | Carbonaceous Chondrites | 3 of 3 | 3 of 3 |
| DOM19208 | EL4 Chondrite | Enstatite Chondrites | 0 of 3 | 0 of 3 |
| DOM19252 | Winonaite | Achondrites | 3 of 3 | 3 of 3 |
| DOM19330 | CK5 Chondrite | Carbonaceous Chondrites | 2 of 3 | 2 of 3 |
| DOM19336 | H3 Chondrite | Ordinary Chondrites | 1 of 3 | 2 of 3 |
| DOM23102 | Diogenite (Olivine) | Achondrites | 3 of 3 | 3 of 3 |
| DOM23107 | CO3 Chondrite | Carbonaceous Chondrites | 3 of 3 | 3 of 3 |
| DOM23159 | EL4 Chondrite | Enstatite Chondrites | 0 of 3 | 1 of 3 |
| DOM23163 | CV3 Chondrite | Carbonaceous Chondrites | 3 of 3 | 3 of 3 |
| DOM23183 | Winonaite | Achondrites | 3 of 3 | 3 of 3 |

## How far this goes
- **Descriptive only.** Thirteen meteorites support no interval, no accuracy estimate and no comparison between models.
- **Not certainly independent.** All are from the Dominion Range and their pairing fields are empty. Pairing with one of the benchmark's Dominion Range falls cannot be excluded.
- **Different material.** The images have another size and file format, and nine meteorites have classifications outside the 32 types.
- **The Swin + VLM combination was not scored** on them.
- **Generalization beyond the U.S. Antarctic collection is untested.**
