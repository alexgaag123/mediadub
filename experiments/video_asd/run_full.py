"""Process an entire episode in bounded parts using the existing video ASD runner."""

import argparse
from html import escape
import json
import math
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent


def streams(video):
    info = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(video)]
    )
    return json.loads(info)["streams"]


def select_streams(video, requested):
    info = streams(video)
    picture = next((item["index"] for item in info if item["codec_type"] == "video"
                    and not item.get("disposition", {}).get("attached_pic")), None)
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


def write_json(path, value):
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk-duration", type=int, default=120)
    parser.add_argument("--audio-stream", type=int)
    parser.add_argument("--markup", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--detector", choices=("both", "scrfd", "yolo"), default="both")
    args = parser.parse_args()
    if not 1 <= args.chunk_duration <= 180:
        parser.error("--chunk-duration должен быть от 1 до 180 секунд.")
    try:
        args.video = args.video.resolve(strict=True)
        args.out = args.out.resolve()
        info = args.video.stat()
        job = {"video": str(args.video), "bytes": info.st_size, "mtime_ns": info.st_mtime_ns,
               "chunk_duration": args.chunk_duration, "device": args.device,
               "detector": args.detector, "audio_stream": args.audio_stream}
        if args.markup:
            args.markup = args.markup.resolve(strict=True)
            job["markup"] = args.markup.read_text(encoding="utf-8")
        stamp = args.out / "job.json"
        if stamp.exists():
            if json.loads(stamp.read_text(encoding="utf-8")) != job:
                raise ValueError("Вход или параметры изменились. Укажи новую папку --out.")
        elif args.out.exists() and any(args.out.iterdir()):
            raise ValueError("Выбери пустую папку --out для полного прогона.")
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(stamp, job)
        total = float(subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", str(args.video),
        ], text=True))
        if not math.isfinite(total) or total <= 0:
            raise ValueError("Не удалось определить длительность серии.")
        detectors = ("scrfd", "yolo") if args.detector == "both" else (args.detector,)
        count = math.ceil(total / args.chunk_duration)
        parts, rows = [], []
        for index in range(count):
            start = index * args.chunk_duration
            length = min(args.chunk_duration, total - start)
            folder = args.out / f"part_{index + 1:04d}"
            summary_path = folder / "summary.json"
            print(f"Часть {index + 1}/{count}, {start:.1f}–{start + length:.1f} с", flush=True)
            if folder.exists():
                required = [summary_path, *(folder / name / "preview.mp4" for name in detectors)]
                if not all(path.is_file() for path in required):
                    raise ValueError(f"Неполный результат в {folder}. Перемести эту папку и повтори запуск.")
                print("Уже готова, пропускаю.", flush=True)
            else:
                command = ["bash", str(HERE / "run.sh"), str(args.video), "--start", str(start),
                           "--duration", str(length), "--out", str(folder),
                           "--device", args.device, "--detector", args.detector]
                if args.audio_stream is not None:
                    command += ["--audio-stream", str(args.audio_stream)]
                if args.markup:
                    command += ["--markup", str(args.markup)]
                subprocess.run(command, check=True)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            parts.append({"folder": folder.name, **summary})
            links = " · ".join(
                f'<a href="{folder.name}/{name}/preview.mp4">{name}</a>' for name in detectors
            )
            rows.append(f"<tr><td>{index + 1}</td><td>{start:.1f}–{start + length:.1f} с</td>"
                        f"<td>{links}</td></tr>")
            page = (
                '<!doctype html><html lang="ru"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                '<title>MediaDub · вся серия</title>'
                '<style>body{font:17px/1.5 system-ui;max-width:900px;margin:40px auto;padding:0 20px}'
                'td,th{padding:10px;text-align:left}a{margin-right:12px}</style>'
                f'<h1>{escape(args.video.name)}</h1><p>Готово частей {len(parts)} из {count}.</p>'
                '<p>ID лиц действуют внутри каждой части. Один персонаж в разных частях '
                'может получить разные номера.</p>'
                '<table><tr><th>Часть</th><th>Время в серии</th><th>Видео с рамками</th></tr>'
                + "".join(rows) + "</table></html>"
            )
            partial = args.out / "index.html.partial"
            partial.write_text(page, encoding="utf-8")
            partial.replace(args.out / "index.html")
            write_json(args.out / "episode_summary.json",
                       {"duration": total, "completed_parts": len(parts), "total_parts": count,
                        "parts": parts})
        subprocess.run(["bash", str(HERE / "run.sh"), "link-faces", str(args.out),
                        "--device", args.device], check=True)
        print(f"Вся серия обработана. Открой {args.out / 'index_global.html'}", flush=True)
    except KeyboardInterrupt:
        parser.exit(130, "\nОстановлено. Повтори команду для продолжения с готовых частей.\n")
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
