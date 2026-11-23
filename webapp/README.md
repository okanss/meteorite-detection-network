# Patch Swin Demo Web App

This Streamlit app provides a simple UI to run the Patch-Swin meteorite classifier on uploaded or gallery images.

## Quick start

1. Install requirements

```bash
pip install -r requirements/webapp.txt
```

2. Run the app

```bash
streamlit run webapp/app.py
```

## Configuration

Use the sidebar to set:

- Checkpoint path (required)
- Dataset JSON path (optional, used for labels and gallery filtering)
- Gallery images directory (optional)
- Patch size, stride, max patches

Defaults are pulled from webapp/Data (not tracked; see below) when available.

If the checkpoint does not include label maps, the app needs `data/antarctic_ts_dataset.json.gz` to build them.

## Required local files (not in the repository)

The checkpoint (`best_model.pth`) and the image folder are too large for Git. Place them in
`webapp/Data/` (git-ignored) or point to them in the sidebar:

```
webapp/Data/best_model.pth      # trained Patch-Swin checkpoint (see the repository Releases page)
webapp/Data/Images/             # thin-section images, see data/README.md
```
