"""Index of all saved test predictions used in the v9 manuscript (path, rows, SHA-256) and one table with the test predictions of the v9 runs. Run from v9/."""
import hashlib, sys
from pathlib import Path
sys.path.insert(0, "manuscript")
from v9_numbers import *
OUT = V9 / "Prediction_Files"; ROOT = V9.parent; NAMES = ("test_predictions.csv", "predictions.csv", "answers_scored.csv", "scores.csv"); rows, parts = [], []
for tag, base in (("v9", RUNS9), ("v7", RUNS), ("v8", V8 / "Experiments/results_20261220_0531/runs")):
    for d in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.lower().startswith(("smoke", "logs"))):
        fs = [f for f in sorted(d.rglob("*.csv")) if "predict" in f.name or f.name in NAMES]
        for f in fs:
            q = pd.read_csv(f, dtype=str); rows.append(dict(version=tag, run=d.name, file=str(f.relative_to(ROOT)), rows=len(q), unique_images=q["image_id"].nunique() if "image_id" in q else "", columns=" ".join(q.columns[:8]), sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
            if tag == "v9" and f.name == "test_predictions.csv" and "image_id" in q: parts.append(q.assign(run=d.name))
for f in sorted(list(RUNS9.glob("B7_dino_s*/test_probs.npz")) + list(RUNS9.glob("B9_*/scores.npz"))):      # DINOv2 and the new meteorites are stored as probability arrays
    z = np.load(f, allow_pickle=True); n = len(z[z.files[0]]); rows.append(dict(version="v9", run=f.parent.name, file=str(f.relative_to(ROOT)), rows=n, unique_images="", columns=" ".join(z.files[:8]), sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
ix = pd.DataFrame(rows); ix.to_csv(OUT / "Prediction_File_Index.csv", index=False)
al = pd.concat(parts); al = al[["run"] + [c for c in al if c != "run"]]; al.to_csv(OUT / "v9_test_predictions_all_runs.csv.gz", index=False)
print(ix.groupby("version").agg(runs=("run", "nunique"), files=("file", "size"), rows=("rows", "sum"))); print("v9 table:", al.run.nunique(), "runs,", len(al), "rows,", list(al.columns)); print("duplicate image within a run:", int(al.duplicated(["run", "image_id"]).sum()))
