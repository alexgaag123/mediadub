"""Link saved ArcFace tracks across an episode and render previews with common face IDs."""

import argparse
from html import escape
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pipeline import FPS, face_ids
from experiments.video_asd.run_full import write_json


def global_ids(parts, detector, threshold):
    import numpy as np

    tracks, embeddings, locations = [], [], []
    for folder, summary in parts:
        rows = json.loads((folder / detector / "av_tracks.json").read_text(encoding="utf-8"))
        vectors = np.load(folder / detector / "av_emb.npy", allow_pickle=False)
        if vectors.shape != (len(rows), 512):
            raise ValueError(f"{folder / detector}: неверная форма эмбеддингов.")
        for index, (row, vector) in enumerate(zip(rows, vectors)):
            norm = np.linalg.norm(vector)
            valid = np.isfinite(vector).all() and norm > 0
            embeddings.append(vector / norm if valid else np.zeros(512))
            tracks.append({**row, "f0": row["f0"] + round(summary["start"] * FPS),
                           "n_emb": row["n_emb"] if valid else 0})
            locations.append((folder.name, index))
    mapping = face_ids(tracks, np.asarray(embeddings).reshape(-1, 512), face_t=threshold)
    # Dense labels follow first appearance and stay identical across all parts in this run.
    labels = {}
    result = {folder.name: {} for folder, _ in parts}
    for i, (part, track) in enumerate(locations):
        labels.setdefault(mapping[i], len(labels))
        result[part][track] = labels[mapping[i]]
    return result


def geometry(folder, detector, tracks, providers):
    import av_stage
    import numpy as np
    from insightface import model_zoo
    from experiments.video_asd.run import MODELS
    from experiments.video_asd.yolo_face import YoloFace

    cache = folder / detector / "av_geometry.npz"
    if not cache.is_file():
        print(f"{folder.name}/{detector}: восстанавливаю рамки лиц", flush=True)
        if detector == "scrfd":
            model = model_zoo.get_model(str(MODELS / "det_10g.onnx"), providers=providers)
            model.prepare(ctx_id=0 if providers[0] == "CUDAExecutionProvider" else -1,
                          input_size=(640, 640), det_thresh=0.5)
        else:
            model = YoloFace(MODELS / "yolov8n-face.onnx", providers)
        rebuilt = av_stage.detect_tracks(folder / "clip.mp4", model, progress=True)
        last_frame = round(float(json.loads((folder / "summary.json").read_text())["duration"])
                           * av_stage.FPS)
        rebuilt = [row for row in rebuilt if row["f0"] < last_frame]
        if len(rebuilt) != len(tracks) or any(
            old["f0"] != new["f0"] or len(old["scores"]) != len(new["s"])
            for old, new in zip(tracks, rebuilt)
        ):
            raise ValueError(f"{folder}/{detector}: рамки при повторном обнаружении изменились. "
                             "Повтори полный прогон в новой папке обновлённым скриптом.")
        partial = cache.with_suffix(".partial.npz")
        np.savez_compressed(partial, **{
            f"{i}_{key}": row[key] for i, row in enumerate(rebuilt) for key in ("s", "x", "y")
        })
        partial.replace(cache)
    with np.load(cache, allow_pickle=False) as data:
        return [
            {**row, **{key: data[f"{i}_{key}"] for key in ("s", "x", "y")}}
            for i, row in enumerate(tracks)
        ]


def link_episode(args):
    import onnxruntime as ort
    from experiments.video_asd.run import draw_preview

    report = json.loads((args.out / "episode_summary.json").read_text(encoding="utf-8"))
    if report["completed_parts"] != report["total_parts"]:
        raise ValueError("Сначала заверши обработку всех частей серии.")
    parts = [(args.out / row["folder"], row) for row in report["parts"]]
    detectors = tuple(parts[0][1]["detectors"])
    providers = ["CPUExecutionProvider"]
    if args.device == "cuda":
        ort.preload_dlls()
        if "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
    maps = {name: global_ids(parts, name, args.face_distance) for name in detectors}
    rows = []
    for folder, summary in parts:
        links = []
        for detector in detectors:
            mapping = maps[detector][folder.name]
            target = folder / detector / "preview_global.mp4"
            stamp = folder / detector / "face_ids_global.json"
            identity = {str(key): value for key, value in mapping.items()}
            if not (target.is_file() and stamp.is_file()
                    and json.loads(stamp.read_text(encoding="utf-8")) == identity):
                tracks = json.loads((folder / detector / "av_tracks.json").read_text(encoding="utf-8"))
                coords = geometry(folder, detector, tracks, providers)
                partial = target.with_name("preview_global.partial.mp4")
                draw_preview(folder / "clip.mp4", partial, coords, mapping)
                partial.replace(target)
                write_json(stamp, identity)
            links.append(f'<a href="{folder.name}/{detector}/preview_global.mp4">{detector}</a>')
        start = summary["start"]
        rows.append(f"<tr><td>{start:.1f}–{start + summary['duration']:.1f} с</td>"
                    f"<td>{' · '.join(links)}</td></tr>")
        print(f"{folder.name}: общие ID записаны", flush=True)
    page = (
        '<!doctype html><html lang="ru"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>MediaDub · общие ID лиц</title>'
        '<style>body{font:17px/1.5 system-ui;max-width:900px;margin:40px auto;padding:0 20px}'
        'td,th{padding:10px;text-align:left}</style>'
        f'<h1>{escape(Path(parts[0][1]["video"]).name)}</h1>'
        '<p>Общие ID по всей серии. YOLO и SCRFD имеют собственную нумерацию.</p>'
        '<table><tr><th>Время в серии</th><th>Видео с общими ID</th></tr>'
        + "".join(rows) + "</table></html>"
    )
    partial = args.out / "index_global.html.partial"
    partial.write_text(page, encoding="utf-8")
    partial.replace(args.out / "index_global.html")
    write_json(args.out / "global_faces.json", {
        "face_distance": args.face_distance, "detectors": maps,
    })
    print(f"Открой {args.out / 'index_global.html'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--face-distance", type=float, default=0.45)
    args = parser.parse_args()
    if not 0 < args.face_distance < 1:
        parser.error("--face-distance должен быть между 0 и 1.")
    args.out = args.out.resolve()
    try:
        link_episode(args)
    except KeyboardInterrupt:
        parser.exit(130, "\nОстановлено. Повтори команду для продолжения.\n")
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Ошибка: {error}\n")


if __name__ == "__main__":
    main()
