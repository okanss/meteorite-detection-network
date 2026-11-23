#!/usr/bin/env bash
# Produce Fig. 4 (SHAP attributions) from the trained stage-1 checkpoint.
#
#   ./run_all.sh /path/to/stage1_checkpoint.pt
#
# Optional environment variables:
#   MODEL_DEF=model_def.py   training model class / preprocessing (see model_def_template.py)
#   CLASSES="A,B,..."        stage-1 class names in training label order (7 groups)
#   TEST_DIR=/path/to/test   held-out XPL test images -> panel e averaged over them
#   CURVE_LIMIT=100          max test images for panel e
#   PYTHON=python3           interpreter to use
#   SKIP_INSTALL=1           do not pip-install requirements.txt
#   EXTRA_ARGS="..."         extra flags for shap_explain.py (e.g. "--nsamples 2000")
set -euo pipefail
cd "$(dirname "$0")"

CKPT="${1:?usage: ./run_all.sh /path/to/stage1_checkpoint.pt}"
PY="${PYTHON:-python3}"
CLASSES="${CLASSES:-Achondrites,Carbonaceous chondrites,Ordinary chondrites,Enstatite chondrites,Irons,Stony-irons,Other chondrites}"
IMAGES=(figure_data/ansmet/ALH81261_xn.jpg figure_data/ansmet/ALH84191_xn.jpg figure_data/ansmet/ALH84206_xn.jpg)

if [ -z "${SKIP_INSTALL:-}" ]; then
  "$PY" -m pip install -q -r requirements.txt
fi

ARGS=(--checkpoint "$CKPT" --classes "$CLASSES")
[ -n "${MODEL_DEF:-}" ] && ARGS+=(--model-def "$MODEL_DEF")
read -r -a EXTRA <<< "${EXTRA_ARGS:-}"

echo "== 1/4 sanity check (expected: Achondrites, Carbonaceous chondrites, Enstatite chondrites)"
"$PY" figure_scripts/shap_explain.py "${ARGS[@]}" --check --images "${IMAGES[@]}"

echo "== 2/4 SHAP for the three example thin sections"
"$PY" figure_scripts/shap_explain.py "${ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --images "${IMAGES[@]}" --out figure_data/shap

if [ -n "${TEST_DIR:-}" ]; then
  echo "== 3/4 deletion curves over held-out images in $TEST_DIR"
  "$PY" figure_scripts/shap_explain.py "${ARGS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} --curve-dir "$TEST_DIR" \
      --curve-limit "${CURVE_LIMIT:-100}" --out figure_data/shap
else
  echo "== 3/4 skipped (set TEST_DIR to average panel e over held-out images)"
fi

echo "== 4/4 build figure"
"$PY" figure_scripts/build_fig4.py

rm -f results_fig4.zip
if command -v zip >/dev/null 2>&1; then
  zip -q -r results_fig4.zip figure_data/shap Fig-4-shap.pdf Fig-4-shap.png
else
  "$PY" -c "import shutil, os; os.makedirs('_r', exist_ok=True); [shutil.copytree(p, '_r/'+p) if os.path.isdir(p) else shutil.copy(p, '_r') for p in ['figure_data/shap','Fig-4-shap.pdf','Fig-4-shap.png']]; shutil.make_archive('results_fig4','zip','_r'); shutil.rmtree('_r')"
fi
echo "Done: Fig-4-shap.pdf, Fig-4-shap.png and results_fig4.zip (send this zip back)."
