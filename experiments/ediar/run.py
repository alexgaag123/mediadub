"""Run the official eDIAR pipeline on the speech stem of a MediaDub episode."""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


HERE = Path(__file__).resolve().parent
REPO = HERE / "upstream"
RATE = 16000


def save_results(out, turns, summary):
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        target = Path(temp) / "result"
        target.mkdir()
        (target / "turns.json").write_text(json.dumps(turns, indent=2) + "\n", encoding="utf-8")
        (target / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
        recording = summary["recording_id"]
        rttm = "".join(f"SPEAKER {recording} 1 {start:.3f} {end-start:.3f} <NA> <NA> {speaker} <NA> <NA>\n"
                       for start, end, speaker in turns)
        (target / "diarization.rttm").write_text(rttm, encoding="utf-8")
        target.rename(out)


def run(args):
    if not (REPO / "emeans_diar").is_dir():
        raise ValueError(f"Сначала запусти bash {HERE / 'setup.sh'}")
    audio = (args.episode / "vocals.wav").resolve(strict=True)
    out = args.out.resolve()
    if out.exists():
        raise ValueError(f"{out} уже существует. Выбери новую папку --out.")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
    os.environ.setdefault("MKL_NUM_THREADS", "4")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "90")

    import numpy as np
    import torch

    sys.path.insert(0, str(REPO))
    from emeans_diar import SlotEMeansDiarizer

    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("PyTorch не видит CUDA. Проверь nvidia-smi или укажи --device cpu.")
    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(audio), "-map", "0:a:0"]
    if args.seconds is not None:
        command.extend(["-t", str(args.seconds)])
    command.extend(["-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1"])
    pcm = subprocess.check_output(command)
    wav = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
    duration = len(wav) / RATE
    if duration < 1:
        raise ValueError("Нужно хотя бы 1 с аудио.")

    print(f"{audio} · {duration:.1f} с · {args.mode} · {args.device}", flush=True)
    print("Загрузка Nemotron-3 Diarization и WeSpeaker ResNet34-LM.", flush=True)
    init_started = time.perf_counter()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = SlotEMeansDiarizer(device=args.device, streaming=args.mode == "streaming")
    init_time = time.perf_counter() - init_started
    print("Модели готовы. eDIAR определяет интервалы говорящих.", flush=True)
    started = time.perf_counter()
    raw = model.diarize(wav, RATE)
    if args.device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started

    turns = []
    for start, end, speaker in raw:
        start, end = round(max(0.0, float(start)), 3), round(min(duration, float(end)), 3)
        if start < end:
            turns.append([start, end, f"EDIAR_{speaker:02d}"])
    turns.sort()
    summary = {
        "recording_id": "_".join(args.episode.resolve().name.split()),
        "audio": str(audio),
        "audio_seconds": duration,
        "seconds_limit": args.seconds,
        "mode": args.mode,
        "device": args.device,
        "upstream_commit": subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "speaker_count": len({speaker for _, _, speaker in turns}),
        "interval_count": len(turns),
        "setup_seconds": round(init_time, 3),
        "inference_seconds": round(elapsed, 3),
        "real_time_factor": round(elapsed / duration, 4),
        "peak_cuda_allocated_mib": (round(torch.cuda.max_memory_allocated() / 2**20, 1)
                                    if args.device == "cuda" else None),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    save_results(out, turns, summary)
    print(f'{summary["speaker_count"]} ID, {len(turns)} интервалов за {elapsed:.1f} с. Результат в {out}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="Папка прогона MediaDub с vocals.wav")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float, help="Взять первые N секунд для пробного запуска")
    parser.add_argument("--mode", choices=("offline", "streaming"), default="offline")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds < 1):
        parser.error("--seconds должно быть конечным числом не меньше 1.")
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Ошибка eDIAR: {error}\n")


if __name__ == "__main__":
    main()
