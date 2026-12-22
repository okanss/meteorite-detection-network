# Meteorites classified after the March 2026 snapshot

## What was downloaded
- **When:** 20 December 2026, with the user's approval.
- **Files:** 33 thin-section images (55.72 MB) of 13 meteorites, from NASA's public Antarctic Meteorite Classification Database (`https://curator.jsc.nasa.gov/antmet/samples/images/`). They are stored unchanged in `new_records_images/`.
- **Source of the meteorites:** they were classified in Antarctic Meteorite Newsletter 49(1) (May 2026) and 49(2) (October 2026), after the metadata snapshot of 10 March 2026 on which all v7 and v8 work is based. No model, split, choice or threshold has seen them.
- **File list:** `New_Records_Candidates.csv` holds one row per file:
  - classification and broad group;
  - URL and size;
  - SHA-256;
  - pixel size and chroma subsampling;
  - illumination: stated in the database description for the 49(1) files, taken from the file name for most 49(2) files.

## Contents
| Broad group | Meteorites | In the 32 benchmark types |
|---|---|---|
| Carbonaceous chondrites | DOM 19115 (CM2), DOM 19154 (CO3), DOM 19330 (CK5), DOM 23107 (CO3), DOM 23163 (CV3, "likely") | DOM 19115, 19154, 19330, 23107 |
| Ordinary chondrites | DOM 19076, 19140, 19336 (H3; subtypes 3.6–3.8 only in the description) | none |
| Enstatite chondrites | DOM 19208, DOM 23159 (EL4; possibly paired with each other) | none |
| Achondrites | DOM 19252, DOM 23183 (winonaite, the latter "likely"), DOM 23102 (olivine diogenite) | none |

**Excluded:** DOM 23077 (ungrouped iron: not among the five broad groups; one of its files is a screenshot). Its files were not downloaded.

## Rules of use (fixed before any prediction is made)
- **Scope:** a small descriptive check only: "meteorites classified after the snapshot".
  - broad groups: 13 meteorites, counting DOM 19208 and DOM 23159 as one recorded fall;
  - fine types: 4 meteorites.
  - It is not an independent confirmation and supports no statistical comparison between models.
- **Pairing with the benchmark:** all are from the Dominion Range, and their PAIR fields are empty. Pairing with any of the 99 DOM recorded falls of the benchmark therefore cannot be excluded.
- **Imaging differences:**
  - newer file naming, "Medium_Resolution" files of 1440 × 1024 or 2880 × 2048 pixels, 4:2:0 chroma;
  - at least one burned-in scale bar.
- **Processing:** the images are masked with the same procedure as the benchmark and encoded the same way. They are scored once, by models frozen under `V9_Protocol.md`, after the protocol is fixed.
- **Before scoring:** no prediction on these images is made or looked at before the protocol is frozen.
