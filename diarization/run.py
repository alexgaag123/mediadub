"""Prepare speaker-labeled lines for dubbing with MediaDub and SCRFD."""

import argparse
import fcntl
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.video_asd.compare_episode import fuse, inputs, read
from experiments.video_asd.run_full import select_streams, write_json
from pipeline import export


def file_identity(path):
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def audio_baseline(video, stream, work):
    stage = work / "audio"
    stage.mkdir(exist_ok=True)
    audio = stage / "selected.flac"
    result = stage / audio.stem
    ready = result / "audio_ready.json"
    markup = result / "markup.json"
    if ready.is_file() and all((result / f).is_file()
                               for f in ("markup.json", "vocals.wav", "background.wav")):
        return markup
    if not (ROOT / ".envs/nemo/bin/python").is_file():
        raise ValueError("Сначала выполни bash diarization/setup.sh.")
    if not audio.is_file():
        partial = audio.with_suffix(".partial.flac")
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(video), "-map", f"0:{stream}",
                        "-vn", "-ac", "2", "-ar", "44100", str(partial)], check=True)
        partial.replace(audio)
    print("Очищаю звук, распознаю речь и определяю говорящих по аудио.", flush=True)
    subprocess.run([sys.executable, "-u", str(ROOT / "pipeline.py"), str(audio), "-o", str(stage),
                    "--parakeet-v3"], check=True)
    write_json(ready, {"asr": "nvidia/parakeet-tdt-0.6b-v3"})
    return markup


def make_package(work, video, sources, data, lines, stats):
    result = work / "dub"
    speakers = data.get("speakers", {})
    ids = {line["speaker"] for line in lines}
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", speaker) for speaker in ids):
        raise ValueError("ID говорящих должны подходить для имён папок.")
    genders = {speaker: speakers.get(speaker, {"gender": "unknown", "p": 0.0, "age": None})
               for speaker in ids}
    with tempfile.TemporaryDirectory(dir=work) as temp:
        package = Path(temp) / "dub"
        package.mkdir()
        stems = {}
        for stem, source in sources.items():
            name = f"{stem}.wav"
            shutil.copyfile(source, package / name)
            stems[stem] = name
        export(package, lines, genders)
        write_json(package / "markup.json", dict(data, source=str(video), stems=stems,
                                                  speakers=genders, segments=lines))
        write_json(package / "diarization_summary.json", {"method": "audio+scrfd", **stats})
        package.rename(result)


def process(args):
    video = args.video.resolve(strict=True)
    work = args.out.resolve()
    _, stream = select_streams(video, args.audio_stream)
    markup = args.audio_markup.resolve(strict=True) if args.audio_markup else None
    visual = args.video_results.resolve(strict=True) if args.video_results else work / "video"
    job = {"source": file_identity(video), "audio_stream": stream, "video_device": args.video_device,
           "audio_markup": file_identity(markup) if markup else None,
           "video_results": file_identity(visual / "episode_summary.json") if args.video_results else None}
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"{work}: обработка уже запущена.") from error
        status = work / "job.json"
        if status.is_file():
            if read(status) != job:
                raise ValueError("Изменились входы или настройки. Выбери новую папку --out.")
        elif any(path.name != ".lock" for path in work.iterdir()):
            raise ValueError("Выбери пустую папку --out для первого запуска.")
        else:
            write_json(status, job)
        result = work / "dub" / "markup.json"
        if result.is_file():
            print(f"Готовая разметка: {result}")
            return

        markup = markup or audio_baseline(video, stream, work)
        data = read(markup)
        sources = {stem: (markup.parent / data.get("stems", {}).get(stem, f"{stem}.wav")).resolve(strict=True)
                   for stem in ("vocals", "background")}
        if not args.video_results:
            print("Определяю говорящих в кадре с SCRFD и LR-ASD.", flush=True)
            subprocess.run([sys.executable, str(ROOT / "experiments/video_asd/run_full.py"), str(video),
                            "--out", str(visual), "--detector", "scrfd", "--audio-stream", str(stream),
                            "--device", args.video_device], check=True)
        parts, detectors = inputs(visual, markup, data)
        if ("scrfd" not in detectors or parts[0]["audio_stream"] != stream
                or Path(parts[0]["video"]).name != video.name):
            raise ValueError("Для SCRFD нужны результаты той же серии и звуковой дорожки.")
        video_job = visual / "job.json"
        if video_job.is_file() and read(video_job)["bytes"] != job["source"]["bytes"]:
            raise ValueError("Размер исходного видео у SCRFD отличается. Проверь монтажную версию.")
        face_file = visual / "global_faces.json"
        cached = read(face_file) if face_file.is_file() else {}
        lines, _, stats = fuse(parts, visual, "scrfd", data["segments"], cached)
        make_package(work, video, sources, data, lines, stats)
        print(f"SCRFD изменил ID у {stats['changed']} из {stats['total']} реплик.")
        print(f"Готовая разметка: {result}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audio-stream", type=int, help="Global ffprobe stream index, for example 2 for 0:2")
    parser.add_argument("--audio-markup", type=Path, help="Reuse an audio-only MediaDub markup.json and its stems")
    parser.add_argument("--video-results", type=Path, help="Reuse a complete video ASD output from the same episode")
    parser.add_argument("--video-device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    try:
        process(args)
    except KeyboardInterrupt:
        parser.exit(130, "\nОстановлено. Повтори команду для продолжения.\n")
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Ошибка диаризации: {error}\n")


if __name__ == "__main__":
    main()
