# Protocol of the final evaluation

This file summarizes rules that were fixed elsewhere before scoring. It was written on 22 December 2026, after scoring, and is not itself a frozen document.

- **Frozen sources:** `V9_Protocol.md`, block B9 (lines 1–100; checksum in `V9_Protocol.sha256`), and `New_Records_README.md`, "Rules of use".
- **Status of the data:** no untouched holdout exists inside the benchmark. The new records are a descriptive check.
- **Images:** the 33 files in `Final_Holdout_Manifest.csv`, with checksums.
- **Preparation:** labels covered with the revised masking procedure; JPEG quality 95, full color resolution (4:4:4).
- **Models:** whole-image Swin and balanced Swin, seed 42, one per fall-disjoint split. No choice was made on these images.
- **Scoring:** once. Broad group for 13 meteorites, type for the 4 of the 32 types.
- **Reporting:** counts per model. No interval, no test, no ranking of models, and no description as independent confirmation.
- **Not done:** the Swin + VLM combination was not scored on these images.
