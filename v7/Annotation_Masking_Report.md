# Annotation detection and masking

15 December 2026. Scripts are in `Experiments/scripts/` (03, 03b, 03c, 04). Original images are never modified. Masks are separate PNG files (255 = annotation) at each image's own resolution, in `Experiments/annotation_masks_final/masks/`.

## What is burned into the images

Contact sheets of about 200 images across all three illuminations were inspected with an AI tool (Claude, Anthropic). Almost every image carries two overlays:
- the **meteorite number** (e.g. "LAP 02277"), usually at the bottom left and sometimes at the top;
- a **scale bar with its value** ("1 mm", "2 mm", "200 µm"), usually at the bottom right.

The overlays are drawn in flat white, sometimes grey with a dark outline, and rarely black. Within an imaging batch, font, size and position are identical. The 30× images (file names ending `_30X`) carry a much smaller label and a "200 µm" bar.

This matters for two reasons:
- **The VLM can read the label.** A vision–language model can read the meteorite number directly. A CNN or transformer can learn the glyph shapes of the field-area prefix and season (e.g. "MIL 09…"), which are strongly tied to type through pairing groups. The CO3.05 type, for example, is 92% one fall of MIL stones.
- **It fooled the first duplicate check.** The first geometric duplicate check matched images of *different* meteorites with 40–110 keypoint matches. Every match lay on the identical label and scale-bar glyphs, e.g. "LAP 02277" vs "LAP 03718", where the matches sit on "LAP" and "1 mm".

## Detection procedure (deterministic, no learned model)

1. **Search zones:** only shapes whose centre lies in the top 18% or bottom 30% of the image are considered. That is where every overlay seen in review sits.
2. **Overlay-coloured pixels:**
   - white = min(R,G,B) ≥ 225 and max−min ≤ 30;
   - or locally bright = min ≥ 150, max−min ≤ 45, white top-hat ≥ 40;
   - black = max ≤ 30, max−min ≤ 20.
   Images longer than 1,600 px are analysed on a reduced copy, and the boxes are scaled back.
3. **Glyphs and lines:**
   - **Glyphs:** connected components of height 1.2–15% of the image and width ≤ 4× height.
   - **Lines:** glyphs grouped by horizontal dilation (5% of the image height).
4. **Text check:** each line is read by Tesseract 5 OCR. It is accepted when the text:
   - matches the image's **own meteorite number** (≥ 60% of its characters, in order), or
   - matches a **scale value** ("1 mm", "200 µm"; "Imm" is read as "1mm"), or
   - is another confident text line (confidence ≥ 60).

   A line is also accepted on **geometry alone** when it is a white line of ≥ 4 glyphs of consistent height in the label zones (bottom 20% or top 12%).
5. **Scale bars:** a horizontal opening finds long strokes. A white bar must:
   - lie in a label zone;
   - be ≥ 6% of the image width long and ≤ 3.5% of its height high;
   - be ≥ 85% filled with overlay white;
   - be ≥ 30 grey levels brighter than the rows just above and below, or sit next to a recognised scale value.

   A black bar is accepted only when it lies directly under or over a recognised scale value and no white bar was found. At most two bars are kept per image.
6. **Batch templates** (03b): an imaging batch is defined by image size and file-naming style; in a second level, by image size alone. For each batch and element with ≥ 5 detections in consistent positions (interquartile range of each relative coordinate ≤ 0.04), the median box, enlarged by 15%, is applied to images of that batch where the element was not detected.
7. **Mask:** the union of accepted boxes, padded by 25% of the text height.

**No inpainting.** For experiments, masked pixels are filled with one constant colour per image: the median of that image's unmasked pixels (`04_make_masked_images.py`).

**Thresholds and how they were set.** They were set on a 120-image development sample (seed 3) and two review rounds. Three earlier versions were rejected:
- the first found only 54–64% of meteorite numbers;
- the second took about 1 s per image;
- the third masked thin horizontal strips of real petrographic texture as "scale bars" in bright plane-polarised and reflected-light images, which would have removed mineral content.

## Results (7,555 images)

| | Share of images |
|---|---|
| Meteorite number confirmed by OCR | 81.9% |
| Meteorite-number box from a batch template | 6.1% |
| Meteorite number masked by either route | 87.9% (PPL 79.4%, RL 93.7%, XPL 92.8%) |
| Scale bar detected / bar or value masked | 84.0% / 93.4% |
| Any annotation masked | 98.7% (7,454 of 7,555; corrected 17 Dec, an earlier version of this table said 99.6%) |
| Masked area per image | mean 4.6%, median 4.7%, 95th percentile 7.5% |

The 87.9% figure **undercounts coverage**. When OCR misreads a label, the line is still masked as "other text", so the "meteorite number" flag stays off. Some images also carry no label at all, such as the 16 NASA photographs of ALH 81005.

## Visual check

The masks were checked visually, with the same AI tool, on 48 randomly drawn images (16 per illumination, seed 11) and on 24 images where no meteorite number was flagged. The sheets are in `Experiments/annotation_masks_final/review/`. This check was not made by a petrologist, and it judges only whether overlays are covered.

**Random sample (48 images):**
- The meteorite number was fully masked in 44 of the 46 images that show one (about 96%; 95% CI roughly 85–99%). The 2 misses:
  - a tiny top label on a 30× image (LAP 03979);
  - white text on a white background (MIL 090593).
- The scale bar and value were fully masked in 42 of 48 (88%). The misses are mostly the small "200 µm" bars of 30× images, plus two black bars.
- Petrographic content was masked where there was no label in 1 image: a template box on MIL 090431 (RL). No texture strips remain after the final bar rule.

**Sheet of images with no flagged number (24 images):**
- about 6 are in fact masked (OCR misread the label);
- about 7 have no visible label;
- about 11 show an unmasked white or grey label (e.g. MIL 090645, LEW 88008, DOM 08385).

**Estimate:** about 4–5% of images still show their meteorite number after masking, concentrated in plane-polarised images. The masked experiments (E3–E5, E9, E10) therefore remove most, **not all**, label information. Any residual shortcut would make the masking effect look *smaller*, not larger.

## Controls built into the experiments

- **E8 random-region control:** boxes of the same sizes as the real annotation boxes are filled at random positions that avoid the real annotations, and the real labels stay visible. This separates "losing this much image area" from "losing the label".
- **q95 re-encoding control:** the originals re-encoded at the JPEG quality used for the masked images, so the masking effect is not confused with re-compression.
- **Annotation-only images (E6, E7):** everything outside the mask is filled. These measure how much type information the overlays alone carry.
- **Metadata-only baselines** (`07_metadata_shortcut_baselines.py`): these use no pixels. On the original image-level split, the meteorite number's area code and season, the image size and the file-naming style together predict:

  | Split | Fine type (majority baseline) | Coarse group (majority baseline) |
  |---|---|---|
  | Original image-level | 57.5% (18.5%) | 79.9% (56.3%) |
  | Fall-disjoint | 22.4% (1.9%) | 62.0% (49.3%) |

  Acquisition-batch information therefore remains partly predictive of coarse group even across falls. Masking the labels doesn't remove it, because image size and imaging settings stay.

## Known limitations

- Masks are rectangles around the overlays, not glyph outlines, so a small margin of real content around each label is filled.
- Scale bars on 30× images are missed. *Measured 16 Dec:* all 432 of these whole-section scans carry a blue 200 µm bar, and the mask covers it in only 1 of them. The meteorite number, which matters for the leakage question, is masked on 414 of the 432. The blue bar looks the same on every scan, so it can show that an image is a scan but not which meteorite it is. The masks were left unchanged so that all v7 runs use the same images.
- Masks were not checked by a domain expert. No claim of expert validation is made.
