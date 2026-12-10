"""Compare MediaDub face detectors on a short clip with the same LR-ASD model."""

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

# Resolve MediaDub modules from this bundle when launched from another checkout.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import onnxruntime as ort
import torch
from insightface import model_zoo

import av_stage
from experiments.video_asd.yolo_face import YoloFace
from pipeline import face_ids, line_faces, relabel


HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)], check=True)


def streams(video):
    info = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)]
    )
    return json.loads(info)["streams"]


def select_streams(video, requested):
    info = streams(video)
    picture = next((item["index"] for item in info if item["codec_type"] == "video"
                    and not item["disposition"].get("attached_pic")), None)
    audio = [item for item in info if item["codec_type"] == "audio"]
    if picture is None or not audio:
        raise ValueError("Нужно видео со звуковой дорожкой.")
    if requested is not None:
        if not any(item["index"] == requested for item in audio):
            raise ValueError(f"Поток 0:{requested} не является звуковой дорожкой.")
        return picture, requested
    english = [item for item in audio if item.get("tags", {}).get("language") in ("eng", "en")]
    if len(english) == 1:
        return picture, english[0]["index"]
    if len(audio) == 1:
        return picture, audio[0]["index"]
    choices = ", ".join(f"0:{item['index']} ({item.get('tags', {}).get('language', 'und')})"
                        for item in audio)
    raise ValueError(f"Выбери английскую дорожку через --audio-stream. Доступно {choices}.")


def make_clip(args, out):
    picture, audio = select_streams(args.video, args.audio_stream)
    clip = out / "clip.mp4"
    ffmpeg("-ss", args.start, "-i", args.video, "-t", args.duration,
           "-map", f"0:{picture}", "-map", f"0:{audio}",
           "-vf", "fps=25,scale=-2:min(720\\,ih)", "-pix_fmt", "yuv420p",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", 19,
           "-c:a", "aac", "-b:a", "192k", clip)
    ffmpeg("-i", clip, "-map", "0:a:0", "-c:a", "pcm_s16le", out / "mix.wav")
    return clip, audio


def load_asd(device):
    from loss import lossAV
    from model.Model import ASD_Model

    asd = torch.nn.Module()
    asd.model = ASD_Model()
    asd.lossAV = lossAV()
    checkpoint = torch.load(av_stage.ASD_WEIGHTS, map_location="cpu", weights_only=True)
    state = {name.removeprefix("module."): value for name, value in checkpoint.items()}
    asd.load_state_dict({name: state[name] for name in asd.state_dict()})
    return asd.eval().to(device)


def draw_preview(clip, target, tracks, identities):
    width, height = av_stage.size(clip)
    by_frame = {}
    for index, track in enumerate(tracks):
        for offset, score in enumerate(track["scores"]):
            by_frame.setdefault(track["f0"] + offset, []).append((index, offset, score))
    cmd = [
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-r", str(av_stage.FPS), "-i", "-", "-i", str(clip),
        "-map", "0:v:0", "-map", "1:a:0", "-c:v", "libx264", "-preset", "veryfast",
        "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", str(target),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        try:
            for frame, image in enumerate(av_stage.frames(clip, width, height)):
                image = image.copy()
                for index, offset, score in by_frame.get(frame, []):
                    track = tracks[index]
                    x, y, radius = (int(track[key][offset]) for key in ("x", "y", "s"))
                    color = (0, 220, 0) if score > 0 else (0, 110, 250)
                    cv2.rectangle(image, (x - radius, y - radius), (x + radius, y + radius),
                                  color, 2)
                    label = f"face {identities[index]}  {'speaking' if score > 0 else 'quiet'}"
                    cv2.putText(image, label, (max(0, x - radius), max(18, y - radius - 5)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
                process.stdin.write(image.tobytes())
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError("Не удалось записать видео с рамками.")


def clip_lines(markup, start, length):
    if markup is None:
        return []
    rows = json.loads(markup.read_text(encoding="utf-8"))["segments"]
    return [
        {**row, "start": max(float(row["start"]) - start, 0),
         "end": min(float(row["end"]) - start, length)}
        for row in rows
        if float(row["start"]) < start + length and float(row["end"]) > start
    ]


def save_comparison(path, lines, results, offset):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["start", "end", "audio_id", *results, "text"])
        for index, line in enumerate(lines):
            writer.writerow([
                f'{line["start"] + offset:.3f}', f'{line["end"] + offset:.3f}',
                line["speaker"], *(rows[index]["speaker"] for rows in results.values()),
                line["text"],
            ])


def run(args, work):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("PyTorch не видит CUDA. Проверь nvidia-smi или установи режим cpu.")
    providers = ["CPUExecutionProvider"]
    if args.device == "cuda":
        ort.preload_dlls()
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
    torch.set_num_threads(4)
    cv2.setNumThreads(2)
    asd = load_asd(args.device)
    rec = model_zoo.get_model(str(MODELS / "w600k_r50.onnx"), providers=providers)
    rec.prepare(ctx_id=0 if args.device == "cuda" else -1)
    print(f"LR-ASD: {args.device}; ArcFace: {rec.session.get_providers()}", flush=True)

    clip, audio_stream = make_clip(args, work)
    length = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
         "default=nw=1:nk=1", str(clip)], text=True
    ))
    lines = clip_lines(args.markup, args.start, length)
    summary, line_results = {}, {}
    for name in ("scrfd", "yolo") if args.detector == "both" else (args.detector,):
        print(f"Запуск {name}", flush=True)
        output = work / name
        output.mkdir()
        (output / "mix.wav").symlink_to(work / "mix.wav")
        if name == "scrfd":
            det = model_zoo.get_model(str(MODELS / "det_10g.onnx"), providers=providers)
            det.prepare(ctx_id=0 if args.device == "cuda" else -1,
                        input_size=(640, 640), det_thresh=0.5)
        else:
            det = YoloFace(MODELS / "yolov8n-face.onnx", providers)

        geometry = []
        av_stage.film(clip, output, det, rec, asd, preview_tracks=geometry)
        np.savez_compressed(output / "av_geometry.npz", **{
            f"{i}_{key}": track[key]
            for i, track in enumerate(geometry) for key in ("s", "x", "y")
        })
        tracks = json.loads((output / "av_tracks.json").read_text(encoding="utf-8"))
        identities = face_ids(tracks, np.load(output / "av_emb.npy"))
        draw_preview(clip, output / "preview.mp4", geometry, identities)
        detected = {track["f0"] + j for track in tracks for j in range(len(track["scores"]))}
        speaking = {track["f0"] + j for track in tracks
                    for j, score in enumerate(track["scores"]) if score > 0}
        assigned = line_faces(lines, tracks, identities)
        labeled, changed = relabel(lines, assigned)
        line_results[name] = labeled
        summary[name] = {
            "provider": det.session.get_providers()[0], "face_tracks": len(tracks),
            "seconds_with_face_track": round(len(detected) / av_stage.FPS, 2),
            "seconds_with_speaking_face": round(len(speaking) / av_stage.FPS, 2),
            "lines_with_speaking_face": len(assigned), "lines_reassigned": changed,
        }
        (output / "mix.wav").unlink()
        del det
    if lines:
        save_comparison(work / "speaker_comparison.tsv", lines, line_results, args.start)
    (work / "summary.json").write_text(json.dumps({
        "video": str(args.video), "audio_stream": audio_stream, "start": args.start,
        "duration": length, "device": args.device, "audio_lines": len(lines), "detectors": summary,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float, default=20)
    parser.add_argument("--audio-stream", type=int)
    parser.add_argument("--markup", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--detector", choices=("both", "scrfd", "yolo"), default="both")
    args = parser.parse_args()
    if not (math.isfinite(args.start) and args.start >= 0 and
            math.isfinite(args.duration) and 0 < args.duration <= 180):
        parser.error("Укажи --start ≥ 0 и длительность от 0 до 180 секунд.")
    args.out = args.out.resolve()
    try:
        if args.out.exists():
            raise ValueError(f"Папка {args.out} уже существует. Укажи новый путь в --out.")
        args.video = args.video.resolve(strict=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="video-asd-", dir=args.out.parent) as folder:
            work = Path(folder) / "report"
            work.mkdir()
            run(args, work)
            work.rename(args.out)
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    print(f"Результаты: {args.out}")


if __name__ == "__main__":
    main()
