# Annotation masking: validation, corrections and mask-only shortcut test (v9)

20 December 2026. Everything here is in `v9/Annotation_Validation/`; the scripts are in
`v9/Experiments/scripts/` (`v9_05_mask_audit_sample.py`, `v9_06_mask_corrections.py`, `v9_07_mask_only.py`). The v7 masks,
`v7/`, `v8/` and the image zip were read, never changed.

> **Status of the human review: pending.** The review sheets and forms are ready for O.U. and the co-authors. No human result exists
> yet, and none is reported here. Every judgement below that comes from looking at images was made by an AI model (Claude, Anthropic).
> It is labelled "AI" throughout and must not be reported as expert or human validation.

## 1. What was done

| Step | Output |
|---|---|
| Stratified sample of 250 images | `Annotation_Audit_Manifest.csv`, `Annotation_Audit_Strata.csv` |
| Review sheets and form for human reviewers | `review_sheets/` (5 PDFs of 50 pages, plus one JPEG per page), `Annotation_Audit_Form_template.csv`, `Annotation_Audit_Form_codebook.md` |
| AI-assisted pass over all 250 sheets | `Annotation_Audit_Results_AI.csv` |
| Corrected masks for all 7,555 images | `Corrected_Annotation_Masks/` (masks, manifest, additions, summary) |
| AI re-check of corrected masks | `Corrected_Annotation_Masks/Corrected_Mask_Recheck_AI.csv`, `Expert_Flagged_Images_Check_AI.csv` |
| Masks for the 33 images of meteorites classified after March 2026 | `Corrected_Annotation_Masks/masks_new_records/`, `New_Records_Mask_Manifest.csv`, `New_Records_Mask_Check_AI.csv` |
| Mask-only shortcut classifiers | `Mask_Only_Classification_Results.csv`, `Mask_Only_Features.csv.gz` |

## 2. The audit sample (250 images)

**Sampling frame.** The 7,547 images that are not excluded in `Split_Manifest.csv`. The 8 excluded images are used in no experiment.

**Design.** Fixed seed 20261220.

- **Part 1: stratified random sample, 200 images.**
  - Strata: illumination × acquisition (whole-section scan or microscope field) × the route by which v7 masked the meteorite number (OCR match, label geometry, batch template, not flagged). That gives 19 non-empty strata.
  - Allocation: proportional to the square root of the stratum size, with at least 2 images per stratum. This puts more images into the small, riskier strata.
  - Within each stratum, images were drawn in random order, skipping falls already in the sample.
  - Population rates are estimated with design weights N_h / n_h.
- **Part 2: coverage supplement, 50 images.**
  - Purposive. It makes sure every level of the factors below appears in the sample.
  - It has no design weight and is not used for population estimates.

**Coverage of the 250.**

| Factor | Levels covered |
|---|---|
| Broad group | all 7, each ≥ 6 images |
| Fine type | 104 of 173 types, including all 32 benchmark types (each ≥ 2) |
| Fall | 247 falls (1,120 in the frame) |
| Illumination | PPL 98, XPL 81, RL 68, unassigned 3 |
| Acquisition | 33 whole-section scans, 217 microscope fields |
| Image size | 65 sizes, including every size with ≥ 100 images |
| Imaging batch / naming | 156 batches; 57 naming families, including every family with ≥ 40 images |
| Label position | bottom-left 173, top-left 32, bottom-right 3, top-centre 2, bottom-centre 1, none detected 39 |
| Label colour | white 151, black 26, grey 6, template (colour not measured) 28, none detected 39 |
| Mask area | every bin, from 0 to > 8 % |
| Collection season | 41 of 44 years; every 5-year bin, from ≤ 1984 to ≥ 2015 |
| File extension | jpg 216, JPG 33, jpeg 1 |

The full table is `Annotation_Audit_Strata.csv`.

**Review sheets.** One page per image.
- Page layout:
  - panel 1: the original image;
  - panel 2: the original with the v7 mask outlined in red;
  - panel 3: the masked image as used in the experiments (median-colour fill);
  - panels 4–5: the top 18 % and bottom 30 % of the masked image, enlarged.
- The header gives the expected meteorite number. Type and group are not shown.
- The form `Annotation_Audit_Form_template.csv` has these columns:
  - Q1 meteorite number fully removed;
  - Q2 other text removed;
  - Q3 scale bar and value removed;
  - Q4 residual institutional markings;
  - Q5 petrographic structure unnecessarily masked;
  - Q6 mask boundary quality;
  - Q7 processing artifacts;
  - free comment, reviewer initials and date.
- The allowed answers are defined in `Annotation_Audit_Form_codebook.md`.

## 3. Findings of the AI-assisted pass (AI, not human)

Claude (Anthropic) looked at all 250 sheets and filled the same form. Each row of `Annotation_Audit_Results_AI.csv` says
`assessor = Claude (AI ...) - NOT a human reviewer`. The pass judges only whether overlays are covered. It makes no petrological judgement.

| Finding (AI) | All 250 (count) | Part 1 weighted estimate for the 7,547 images (95 % CI, stratified bootstrap) |
|---|---|---|
| Meteorite number partly or fully visible (of 237 images that print one) | 47 (30 fully, 17 partly) | **9.7 %** (7.2–12.4) |
| Meteorite number fully visible | 30 | 5.3 % (4.6–6.1) |
| Scale bar or value partly or fully visible (of 240 with a scale) | 93 | 23.5 % (18.0–29.4) |
| Blue 200 µm bar left unmasked (whole-section scans) | 33 of 33 scans | 5.7 % (all 429 scans in the frame) |
| Petrography unnecessarily masked | 13 (11 minor, 2 substantial) | 4.8 % (1.9–8.3) |
| Processing artifact noted (mostly black frame strips) | 56 | 20.0 % (14.2–26.1) |
| Mask boundary "poor" | 93 | 22.2 % (16.6–28.2) |
| Other printed text (beyond number and scale) | 0 | – |
| Institutional or other markings | 3 | – |

The three markings are a handwritten mirror-image "MIL 11097,2" on a mount, a hand-drawn mark on a mount, and a faint red mark under a bar.

The weighted estimate of 9.7 % agrees with the 4–5 % *fully* visible numbers that the v7 report estimated, once partly visible numbers are counted.

### Where the residual numbers sit (AI)

- **By v7 route:**
  - v7 "not flagged": 28 of 28 images that print a number still show it.
  - Label geometry: 9 of 28.
  - Batch template: 5 of 26.
  - OCR match: 5 of 155 (boxes ending one or two characters early).
- **Typical misses:**
  - white letters with a dark outline or drop shadow on bright or white backgrounds (26 images);
  - boxes that stop before the first or last characters ("MI", "10A", ",3", "'595'");
  - scan labels outside the v7 search bands (3).
- **Scales:**
  - the value ("1 mm") sits above or below a bar that was masked, and only the bar is covered (45);
  - long thin bars are only partly covered (29);
  - black or two-tone bars (4);
  - grey or white scale boxes (3);
  - the blue I-bar and the "200 µm" box on every scan (33).
- **Artifacts that are not overlays:**
  - black frame strips at the image edges (35 images; acquisition frames);
  - vignetting (4);
  - stitching seams or tile lines on scans (7);
  - one listing mismatch: the label reads ALH 84024, the record is ALH 84028.

## 4. Corrected masks (v9_06)

**Rule.** Corrected mask = v7 mask ∪ added boxes.
- No v7 box is removed. The fill is unchanged: the constant median colour of the unmasked pixels, with no inpainting.
- The format is that of v7: one binary PNG per image, `masks/<image stem>.png`, 255 = fill, at the image's own size, for **all 7,555 images**.
- Where nothing was added, the file is byte-identical to the v7 mask.
- `Corrected_Mask_Manifest.csv` holds image_id, changed, reason, old and new mask fraction, added fraction, the v7 and new SHA-256, route, acquisition and illumination.
- `Corrected_Mask_Additions.csv` lists every added box with the rule that added it.

**Rules**, each derived from a failure seen in the AI pass or the v7 report. The full definitions are in the script header.

| Rule | Images changed |
|---|---|
| A/B blue 200 µm bar and its "200 µm" box, whole-section scans | 432 (all scans) |
| C OCR of the meteorite number on scans (full resolution, top 40 %) | 337 |
| D re-padding of v7 text boxes on scans (label-box edge lines) | 418 |
| E scale value next to a masked bar (lines v7 had rejected) | 1,484 |
| F thin white or black bar lines near scale elements | 1,144 |
| G white numbers with a dark outline (only where v7 did not confirm the number by OCR) | 461 (+149 scale values) |
| H extension of number and value boxes along their text row | 672 numbers, 1,264 values |
| J completion of number boxes to the batch's typical full label | 499 |
| K value zone at the batch's usual bar-to-value offset | 368 |
| L value band beside a bar where unmasked glyphs remain | 935 |
| I relaxed batch template where no number box exists | 241 |

**Totals.**
- 4,376 of 7,555 masks changed (432 scans, 3,944 microscope fields).
- Mean mask fraction rose from 4.64 % to 5.67 %.
- Median added area: 0.17 % of the image; maximum 13.4 %.

**AI re-check of changed masks (AI, not human).** `Corrected_Mask_Recheck_AI.csv`

- **12 changed masks drawn at random**, 2 per rule family:
  - all overlays covered;
  - 2 with minor over-masking;
  - 1 v7 residual fixed.
- **12 of the 47 audit images in which the AI pass saw a number:**
  - 8 fixed (1 of them with a long box over texture);
  - 2 partly fixed: a first letter "D", and a section suffix "3" in a small white box;
  - 2 not fixed: LEW 88010 and QUE 93544, white outlined letters over bright minerals or metal.
- **Rough implication:** about a third of the residual numbers may remain, i.e. on the order of 3 % of images that print a number. This rests on 12 images and is uncertain.

**The 8 images flagged by the expert-package session** (`Expert_Flagged_Images_Check_AI.csv`) are all covered by the corrected masks:

| Image | Flagged for |
|---|---|
| LAP10115c2_1pt25x_rl.jpg | meteorite number |
| MIL090495_2pt5x_ppl.jpg | meteorite number |
| dom10122c2_2pt5x_rl.jpg | meteorite number |
| que94616xn.jpg | meteorite number |
| sza12437c2_2pt5x_ppl.jpg | meteorite number |
| MIL090489_2pt5x_rpl.jpg | first letter of the sample name |
| MIL99301xn.JPG | collection prefix |
| mil11149c2_1pt25x_ppl.jpg | collection prefix |

The v7 masks covered 0–18 % of the flagged boxes; the corrected masks cover 51–100 %. The boxes include margin, so values below 100 % still leave the text covered on the sheets.

**Masks for the 33 images classified after March 2026.** `masks_new_records/`, `New_Records_Mask_Manifest.csv`, `make_new_record_masks.py`

- The procedure was the v7 detector and the v9 corrections, plus rules for this imaging style (5×, "Medium_Resolution" files).
- None of the 33 images prints a meteorite number. Each carries only a white "100 µm" value over a short white bar at the bottom right.
- The general v7/v9 boxes fell on minerals in this style. The final masks therefore keep only the scale overlay:
  - found by OCR of the value next to its bar;
  - otherwise the v7-procedure scale elements in that corner;
  - otherwise a style template box (x 50–99 %, y 78–99.5 %).
- AI visual check of all 33 (`New_Records_Mask_Check_AI.csv`):
  - value and bar covered in all 33;
  - 4 images use the large template box, which also covers section texture;
  - 5 have small extra boxes on mineral edges.
- No model was run on these images.

## 5. Mask-only shortcut test (v9_07)

The classifiers saw no thin-section pixel. They saw only:
- **mask geometry**: box positions, sizes and shapes, the union box, the share of the mask in the label zones, border contact, and a 16 × 12 occupancy grid;
- and/or **file properties**: width, height and aspect; extension and its case; JPEG quality and chroma subsampling; bytes per pixel; and uniform frame strips at the borders.

**Protocol.**
- Data: the 32-type benchmark subset, fall-disjoint splits 1–3.
- Training and choice:
  - trained on the training falls;
  - model and hyperparameters chosen on the validation falls by macro-F1;
  - candidates: logistic regression with C ∈ {0.01, 0.1, 1, 10}; gradient boosting with 15 or 31 leaves.
- Scoring: once on the test falls.
- Intervals: 2,000 bootstrap resamples of test falls.

**Accuracy per test image, mean of the three splits.** Split-1 values with 95 % CIs are in the CSV.

| Classifier (no petrographic content) | Type, 32 classes | Group |
|---|---|---|
| Majority class of the training falls | 1.9 % | 49.2 % |
| v7 mask geometry | 18.6 % | 60.2 % |
| v9 corrected-mask geometry | 18.2 % | 60.9 % |
| File properties only | 19.5 % | 62.6 % |
| v7 mask + file | 20.8 % | 62.1 % |
| v9 corrected mask + file | 21.2 % | 61.0 % |
| *Reference, split 1 only:* v7 metadata-only, all features (number prefix and season, size, naming) | 22.4 % | 62.0 % |
| *Reference, split 1 only:* labels-only Swin, S_E7_annot_B0 | 21.4 % (16.6–26.6) | 59.7 % (53.4–65.8) |
| *Context, split 1:* Swin on masked images, S_E5_masked_B0 | 45.8 % | 85.5 % |

Per meteorite (mean probability, mean of three splits):

| Classifier | Type | Group |
|---|---|---|
| Majority class | 1.8 % | 43.4 % |
| v9 corrected mask | 22.4 % | 66.4 % |
| v9 corrected mask + file | 25.2 % | 66.3 % |
| Labels-only Swin, split 1 | 29.6 % | 62.2 % |

**Reading.**
- The binary mask alone predicts the type about ten times better than the majority class, and the group about 11 points better.
- The mask does about as well as the file properties alone, the v7 metadata-only classifier and the labels-only Swin.
- Correcting the masks does not lower this: 18.6 % → 18.2 % for type, 60.2 % → 60.9 % for group, within the split-to-split spread.
- Interpretation: the signal is not the printed text. The mask's position and shape encode the imaging batch, as image size and file format do. Masking the overlays cannot remove that acquisition shortcut.
- It is still far below what the image models reach on masked images (45.8 % for type, 85.5 % for group on split 1). Most of their accuracy therefore cannot come from mask or file information alone.

## 6. Unresolved artifacts and limits

- **Residual numbers (AI estimate).** About 3 % of images that print a number may still show part of it after correction (from 12 re-checked images).
  - Hardest case: white letters with a dark outline over bright minerals or metal (e.g. LEW 88010, QUE 93544).
  - Also: first or last characters on some labels.
- **Over-masking.**
  - v7 boxes are never removed, so v7 template boxes on images without a printed number are kept (2 audit images with substantial over-masking).
  - Some new boxes are longer than the label (e.g. MIL 13331).
  - 4 of the 33 new-record masks use a large template box.
- **Not overlays, so not masked:**
  - black frame strips at the image edges (about 14 % of audit images);
  - vignetting, stitching seams and tile lines on scans;
  - a handwritten sample number on one mount (MIL 11097,2) and a hand-drawn mark on another;
  - the listing mismatch ALH 84024 / ALH 84028.
- **The fill itself.** Every masked image shows flat rectangles, so the position of the fill still reveals the batch. The mask-only test measures exactly this.
- **Who checked what.** All visual checks here were made by an AI. No petrologist or human reviewer has checked the masks.

## 7. Human review: pending

- O.U. and the co-authors fill `Annotation_Audit_Form_template.csv`, saved as `Annotation_Audit_Form_<initials>.csv`, using the PDFs in `review_sheets/`.
- Human results, and any agreement between humans and the AI pass, will be computed only from the returned forms.
- Until then the manuscript may cite this audit only as an AI-assisted check, with human review pending.
