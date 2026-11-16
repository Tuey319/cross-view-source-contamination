#!/usr/bin/env bash
# One-time setup on a remote Linux GPU box (Apex Glider). Run from the directory holding the uploaded files:
#   bash apex_setup.sh            (expects thesis.bundle, data/, mvtec_unrel/, SHA256SUMS next to it)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="${DEST:-$HOME/thesis}"

echo "== hardware"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv; nproc; free -g; df -h "$HOME"

echo "== checksums"; (cd "$HERE" && sha256sum -c SHA256SUMS)

echo "== code"; [ -d "$DEST/.git" ] || git clone "$HERE/thesis.bundle" "$DEST"
mkdir -p "$DEST/data/raw/realiad/realiad_256"
cp -n "$HERE"/data/realiad_jsons.zip "$DEST/data/raw/realiad/"
cp -n "$HERE"/data/realiad_256/*.zip "$DEST/data/raw/realiad/realiad_256/"
mkdir -p "$HOME/mvtec_unrel"; cp -rn "$HERE"/mvtec_unrel/* "$HOME/mvtec_unrel/"

echo "== python env"; python3 -m venv "$HOME/venv-thesis"; source "$HOME/venv-thesis/bin/activate"
pip install -q --upgrade pip
pip install -q torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
pip install -q -r "$DEST/requirements.txt"
python -m ipykernel install --user --name thesis --display-name "thesis (venv)"
python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
print("transformers", transformers.__version__)
PY
echo "== done. Each session:  source ~/venv-thesis/bin/activate; export RIAD_MVTEC=$HOME/mvtec_unrel; cd $DEST/notebooks"
