# Data

| File | Description |
|---|---|
| `antarctic_ts_dataset.json.gz` | Thin-section subset of the ANSMET metadata: 2,111 meteorite records, 7,560 thin-section images. Schema: `samples[] → {sample_id, sample_number, classification, class1name, class2name, year, weathering, fracturing, images[] → {image_file, image_url, image_category, description}}`. |
| `dataset_summary.json` | Totals for the full database crawl (23,175 records, 35,216 images by category) and the provenance of the metadata. |
| `class_distribution.csv` | Thin-section image and sample counts for all 173 fine classes, with a `kept_min50` flag for the ≥ 50-image filter. |
| `label_hierarchy_min50.json` | Coarse group → fine classes retained by the ≥ 50-image filter. |

The file is read directly by `patch_swin/patch_swin_pipeline` (gzip is handled transparently). Some notebooks expect a plain
`antarctic_full_dataset.json`; decompress with `gunzip -k antarctic_ts_dataset.json.gz` and set the notebook's dataset path
(the schema is a subset of the original one, and only thin-section entries are included).

## Images

Image binaries are not part of this repository. Each entry in the metadata carries the `image_url` of the public ANSMET
image (<https://curator.jsc.nasa.gov/antmet/>). Download only what you need, at a modest rate, and follow NASA's
usage guidance for the Astromaterials Curation website. Put the files in one folder and set `HMP_IMAGES_DIR` to it.

Thin sections are selected with `image_category == "ts"`.

## Provenance and license

Source: NASA Johnson Space Center Astromaterials Acquisition and Curation Office / ANSMET REST API
(`https://curator.jsc.nasa.gov/rest/antmetapi/samples`), collected on the date in `dataset_summary.json`.
U.S. government work; public domain. Please credit *NASA JSC Astromaterials Acquisition and Curation Office / ANSMET*.
