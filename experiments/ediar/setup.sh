#!/usr/bin/env bash
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
revision=0b473dea39102c17c4e5527ebef0b78e20a1bac5
upstream="$here/upstream"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-90}"

for tool in git uv ffmpeg; do
  command -v "$tool" >/dev/null || { echo "Install $tool first." >&2; exit 1; }
done

if [[ ! -d "$upstream/.git" ]]; then
  git init -q "$upstream"
fi
if ! git -C "$upstream" cat-file -e "$revision^{commit}" 2>/dev/null; then
  git -C "$upstream" fetch --quiet --depth 1 https://github.com/KyuDan1/eDIAR.git "$revision"
fi
git -C "$upstream" checkout --quiet --detach "$revision"

uv venv --python 3.12 --allow-existing "$here/.venv"
python="$here/.venv/bin/python"
uv pip install --python "$python" --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0+cu128"
uv pip install --python "$python" -r "$here/requirements.txt"
"$python" - "$upstream" <<'PY'
import sys

import faiss
import torch
import transformers

sys.path.insert(0, sys.argv[1])
from emeans_diar import SlotEMeansDiarizer

print(f"PyTorch {torch.__version__}, Transformers {transformers.__version__}, FAISS {faiss.__version__}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch does not see CUDA. Check nvidia-smi and your NVIDIA driver.")
print("GPU:", torch.cuda.get_device_name())
PY
