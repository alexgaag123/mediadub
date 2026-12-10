#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd -- "$here/../.." && pwd)"
entrypoint=run.py
if [[ "${1:-}" == fuse ]]; then
  shift
  for python in "$root/.envs/video-asd-cuda/bin/python" "$root/.envs/video-asd-cpu/bin/python"; do
    if [[ -x "$python" ]]; then
      exec "$python" "$here/compare_episode.py" "$@"
    fi
  done
  exec python3 "$here/compare_episode.py" "$@"
fi
if [[ "${1:-}" == link-faces ]]; then
  entrypoint=link_faces.py
  shift
fi
mode=cuda
for ((i = 1; i <= $#; i++)); do
  if [[ "${!i}" == --device=cpu ]]; then
    mode=cpu
  elif [[ "${!i}" == --device && i -lt $# ]]; then
    j=$((i+1))
    mode="${!j}"
  fi
done
if [[ "$mode" != cpu && "$mode" != cuda ]]; then
  echo "Choose --device cpu or --device cuda." >&2
  exit 2
fi
python="$root/.envs/video-asd-$mode/bin/python"
if [[ ! -x "$python" ]]; then
  echo "Run bash experiments/video_asd/setup.sh $mode first." >&2
  exit 1
fi
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec "$python" "$here/$entrypoint" "$@"
