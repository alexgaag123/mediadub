#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-90}"
for tool in uv git curl ffmpeg ffprobe; do
  command -v "$tool" >/dev/null || { echo "Install $tool first." >&2; exit 1; }
done

uv sync --frozen --python 3.12
uv venv --allow-existing --python 3.12 .envs/nemo
uv pip install --python .envs/nemo/bin/python -r diarization/requirements-nemo.txt
.venv/bin/python - <<'PY'
import torch
import soundfile
from audio_separator.separator import Separator

if not torch.cuda.is_available():
    raise SystemExit("PyTorch does not see CUDA. Check nvidia-smi and your NVIDIA driver.")
print("Audio pipeline GPU:", torch.cuda.get_device_name())
PY
.envs/nemo/bin/python - <<'PY'
import torch
from nemo.collections.asr.models import ASRModel, SortformerEncLabelModel

if not torch.cuda.is_available():
    raise SystemExit("NeMo does not see CUDA.")
print("NeMo GPU:", torch.cuda.get_device_name())
PY
bash experiments/video_asd/setup.sh cuda
