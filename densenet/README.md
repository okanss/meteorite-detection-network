# DenseNet121 baseline

Colab notebooks (`notebooks/`):

- `Antarctic_DenseNet121_Colab.ipynb` — flat DenseNet121 (ImageNet weights, new classifier head) on the thin-section images.
- `Hierarchical_DenseNet121_End_to_End.ipynb` — Stage 1 (coarse, `class1name`) and Stage 2 (fine, `classification`) models with routed inference.

Configuration is read from environment variables (`ANT_*` / `HMP_*`) such as epochs, batch size, learning rate and the
minimum samples per class; see the first cells of each notebook. Install with `pip install -r requirements.txt`.
