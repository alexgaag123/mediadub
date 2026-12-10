#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../.." && pwd)"
mode="${1:-cuda}"

case "$mode" in
  cuda) torch_channel=cu128; ort=onnxruntime-gpu; ort_version=1.22.0 ;;
  cpu)  torch_channel=cpu; ort=onnxruntime; ort_version=1.22.1 ;;
  *) echo "Usage: bash experiments/video_asd/setup.sh [cuda|cpu]" >&2; exit 2 ;;
esac
for tool in uv ffmpeg ffprobe git curl; do
  command -v "$tool" >/dev/null || { echo "Install $tool first." >&2; exit 1; }
done

env_dir="$root/.envs/video-asd-$mode"
uv venv --python 3.12 --allow-existing "$env_dir"
python="$env_dir/bin/python"
uv pip install --python "$python" --index "https://download.pytorch.org/whl/$torch_channel" \
  "torch==2.8.0+$torch_channel"
uv pip install --python "$python" \
  "$ort==$ort_version" 'insightface==2.1' 'opencv-python==5.0.0.93' \
  'scenedetect==0.6.7.1' 'python-speech-features==0.6' 'scipy' 'tqdm'
if [[ "$mode" == cuda ]]; then
  # InsightFace also installs the CPU wheel, which can overwrite the shared module.
  uv pip install --python "$python" --reinstall-package "$ort" --no-deps "$ort==$ort_version"
fi
MEDIA_ASD_DEVICE="$mode" "$python" - <<'PY'
import os
import cv2
import torch
import onnxruntime as ort
import insightface

if os.environ["MEDIA_ASD_DEVICE"] == "cuda":
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch does not see CUDA. Check nvidia-smi and the NVIDIA driver.")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise SystemExit("ONNX Runtime does not provide CUDA.")
    print("GPU:", torch.cuda.get_device_name())
print("OpenCV:", cv2.__version__, "PyTorch:", torch.__version__,
      "ONNX providers:", ort.get_available_providers())
PY

mkdir -p "$here/models" "$root/third_party"
lr="$root/third_party/LR-ASD"
revision=1b6dcd2d8fc2895683de6508ec6294ec47d388ca
if [[ ! -f "$lr/weight/pretrain_AVA.model" ]]; then
  temp="$(mktemp -d)"
  trap 'rm -rf -- "$temp"' EXIT
  git -C "$temp" init -q
  git -C "$temp" fetch --quiet --depth 1 https://github.com/Junhua-Liao/LR-ASD.git "$revision"
  git -C "$temp" checkout --quiet --detach FETCH_HEAD
  mkdir -p "$lr"
  cp -R -- "$temp/model" "$temp/weight" "$temp/loss.py" "$temp/ASD.py" "$temp/LICENSE" "$lr/"
fi
printf '%s  %s\n' \
  '85e6c77fc981595234790d1e128ebb60352d37726b2445e0ef8891e2512fe9e3' \
  "$lr/weight/pretrain_AVA.model" | sha256sum --check --status

download() {
  local url="$1" target="$2" digest="$3"
  if [[ ! -f "$target" ]] || ! printf '%s  %s\n' "$digest" "$target" | sha256sum --check --status; then
    curl -fL --retry 3 --output "$target.partial" "$url"
    printf '%s  %s\n' "$digest" "$target.partial" | sha256sum --check
    mv -- "$target.partial" "$target"
  fi
}

download 'https://github.com/yakhyo/yolov8-face-onnx-inference/releases/download/weights/yolov8n-face.onnx' \
  "$here/models/yolov8n-face.onnx" '33f3951af7fc0c4d9b321b29cdcd8c9a59d0a29a8d4bdc01fcb5507d5c714809'

local_buffalo="$HOME/.insightface/models/buffalo_l"
for model in det_10g.onnx w600k_r50.onnx; do
  if [[ ! -s "$here/models/$model" && -s "$local_buffalo/$model" ]]; then
    cp -- "$local_buffalo/$model" "$here/models/$model"
  fi
done
if [[ ! -s "$here/models/det_10g.onnx" || ! -s "$here/models/w600k_r50.onnx" ]]; then
  download 'https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip' \
    "$here/models/buffalo_l.zip" '80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f'
  "$python" - "$here/models" <<'PY'
import shutil
import sys
from pathlib import Path
from zipfile import ZipFile

folder = Path(sys.argv[1])
with ZipFile(folder / "buffalo_l.zip") as bundle:
    entries = {Path(name).name: name for name in bundle.namelist()}
    for wanted in ("det_10g.onnx", "w600k_r50.onnx"):
        partial = folder / (wanted + ".partial")
        with bundle.open(entries[wanted]) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target)
        partial.replace(folder / wanted)
PY
fi
printf '%s  %s\n' \
  '5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91' "$here/models/det_10g.onnx" \
  '4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43' "$here/models/w600k_r50.onnx" \
  | sha256sum --check
echo "Video ASD ready ($mode)."
