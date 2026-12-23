"""Run the same diarization model as the Celery worker, without external services."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from media_dub.core.diarization import WINDOW_SECONDS, DiarizationWorkerModel


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audio-stream", type=int, help="Global ffprobe stream index")
    parser.add_argument("--start", type=float, default=0, help="Start offset in seconds")
    parser.add_argument("--seconds", type=float, help="Optional clip duration")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--embedding-dir", type=Path)
    parser.add_argument("--window-seconds", type=float, default=WINDOW_SECONDS)
    args = parser.parse_args()
    if args.start < 0 or (args.seconds is not None and args.seconds <= 0):
        parser.error("Expected nonnegative start and positive duration")
    if not args.input.is_file():
        parser.error(f"Input does not exist: {args.input}")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error(f"Choose an empty output directory: {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["DIARIZATION_DEVICE"] = args.device
    if args.model_dir:
        os.environ["DIARIZATION_MODEL_PATH"] = str(args.model_dir.resolve())
    if args.embedding_dir:
        os.environ["REDIMNET_MODEL_PATH"] = str(args.embedding_dir.resolve())

    source = args.out / "source.wav"
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        str(args.start),
        "-i",
        str(args.input),
        "-map",
        f"0:{args.audio_stream}" if args.audio_stream is not None else "0:a:0",
    ]
    if args.seconds is not None:
        command.extend(["-t", str(args.seconds)])
    command.extend(["-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", str(source)])
    subprocess.run(command, check=True)

    print("Loading Nemotron 3 Diarization...", flush=True)
    started = time.monotonic()
    model = DiarizationWorkerModel(window_seconds=args.window_seconds)
    print(f"Detected device: {model.device}. Analysing audio...", flush=True)
    chunks = model.diarization(source.read_bytes())
    rows, rttm, tsv = [], [], ["start_ms\tend_ms\tspeaker_id\twav"]
    for index, chunk in enumerate(chunks, 1):
        filename = f"{index:05d}_{chunk.speaker_id}.wav"
        (args.out / filename).write_bytes(chunk.wav_bytes)
        start, end = chunk.start_time_ms, chunk.end_time_ms
        rows.append(
            {
                "start_time_ms": start,
                "end_time_ms": end,
                "speaker_id": chunk.speaker_id,
                "wav": filename,
            }
        )
        rttm.append(
            f"SPEAKER source 1 {start / 1000:.3f} {(end - start) / 1000:.3f} "
            f"<NA> <NA> {chunk.speaker_id} <NA> <NA>"
        )
        tsv.append(f"{start}\t{end}\t{chunk.speaker_id}\t{filename}")
    (args.out / "chunks.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.out / "diarization.rttm").write_text("\n".join(rttm) + "\n", encoding="utf-8")
    (args.out / "segments.tsv").write_text("\n".join(tsv) + "\n", encoding="utf-8")
    summary = {
        "device": model.device,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "source_offset_seconds": args.start,
        "window_seconds": args.window_seconds,
        "link_threshold": model.threshold,
        "segments": len(chunks),
        "speakers": sorted({c.speaker_id for c in chunks if c.speaker_id is not None}),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Results: {args.out.resolve()}")


if __name__ == "__main__":
    main()
