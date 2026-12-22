# Annotation mask audit: review form codebook

One row per audit item (A001-A250) in `Annotation_Audit_Form_template.csv`. Each reviewer copies the template, fills it
and saves it as `Annotation_Audit_Form_<initials>.csv`. The review sheets (one page per item, same order) are the PDFs in
`review_sheets/`; panel numbers below refer to the page.

Judge the **masked image** (panels 3, 4 and 5). Panel 2 shows where the mask lies. Type and group are deliberately not shown.

| Column | Allowed answers | Meaning |
|---|---|---|
| Q1_meteorite_number_fully_removed | `yes` / `partly visible` / `fully visible` / `no number on original` / `unsure` | Is any character of the printed meteorite number (expected number in the page header) still legible or recognisable in the masked image? `partly visible` = some characters or glyph fragments remain. |
| Q2_other_text_removed | `yes` / `partly visible` / `fully visible` / `no other text on original` / `unsure` | Any other printed text (magnification, section number, dates, initials, file text) apart from the meteorite number and the scale value. |
| Q3_scale_bar_and_value_removed | `yes` / `bar visible` / `value visible` / `bar and value visible` / `partly visible` / `no scale bar on original` / `unsure` | Scale bar (white, black or blue) and its value ("1 mm", "200 µm"). |
| Q4_residual_institutional_markings | `none` / `present` / `unsure` | Logos, stamps, borders or frames added by the imaging software, coloured marks, arrows, rulers. Describe in the comment. |
| Q5_petrographic_structure_unnecessarily_masked | `none` / `minor` / `substantial` / `unsure` | Real thin-section content (minerals, chondrules, matrix, section edge) covered by the mask where there is no overlay. `minor` = a margin around a label or a small box; `substantial` = a visible part of the section that a petrologist would want to see. |
| Q6_mask_boundary_quality | `good` / `acceptable` / `poor` | `good` = the boxes fit the overlays with a small margin; `acceptable` = loose but harmless; `poor` = cuts through an overlay or is far too large. |
| Q7_processing_artifacts | `none` / `present` / `unsure` | Halos, shadows or outline remnants of glyphs or bars left at the edge of a box, a fill colour that makes a box stand out unusually strongly (the flat rectangles themselves are expected in every masked image and are not an artifact by themselves), JPEG blocking, black or white frames, stitching seams, cropped or rotated images. Describe in the comment. |
| free_comment | free text | Anything else, e.g. which characters remain visible. |
| reviewer_initials | text | Initials of the human reviewer. |
| review_date | YYYY-MM-DD | |

A separate file `Annotation_Audit_Results_AI.csv` holds an AI-assisted pass (Claude, Anthropic) with the same columns. It is
**not** a human review and must not be merged with or reported as one. Human results are recorded only from forms returned
by the reviewers.
