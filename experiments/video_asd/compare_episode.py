"""Compare saved MediaDub audio labels with episode-wide audiovisual relabeling."""

import argparse
import csv
from html import escape
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pipeline import FPS, line_faces, relabel
from experiments.video_asd.link_faces import global_ids
from diarization.evaluation import eval_friends_meld as meld


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def episode_id(path):
    match = re.search(r"S\d{2}E\d{2}", str(path), re.I)
    return match[0].upper() if match else None


def inputs(folder, markup, data):
    report = read(folder / "episode_summary.json")
    parts = report["parts"]
    if not parts or len(parts) != report["completed_parts"] or len(parts) != report["total_parts"]:
        raise ValueError("Для сравнения нужна завершённая серия со всеми частями.")
    first = parts[0]
    duration = float(report["duration"])
    detectors = list(first["detectors"])
    if not detectors or set(detectors) - {"yolo", "scrfd"} or not math.isfinite(duration):
        raise ValueError("Не удалось прочитать детекторы или длительность серии.")
    expected = 0.0
    for part in parts:
        if (part["video"] != first["video"] or part["audio_stream"] != first["audio_stream"]
                or set(part["detectors"]) != set(detectors)):
            raise ValueError(f"{part['folder']}: исходное видео, дорожка или детекторы отличаются.")
        if not (abs(part["start"] - expected) <= .25 and part["duration"] > 0):
            raise ValueError(f"{part['folder']}: проверь временную шкалу частей.")
        expected = part["start"] + part["duration"]
    if abs(expected - duration) > .3:
        raise ValueError("Длительность частей отличается от длительности серии.")
    video = Path(first["video"])
    source = Path(data["source"])
    if source.suffix.lower() in {".mp4", ".mkv", ".avi", ".mov", ".webm"}:
        raise ValueError("Исходный MediaDub автоматически использует видео. Укажи аудиопрогон.")
    if episode_id(source.name) and episode_id(video.name) != episode_id(source.name):
        raise ValueError(f"Разные серии в аудио и видео: {source.name}, {video.name}")
    provenance = markup.parent / "friends_source.json"
    if provenance.is_file():
        audio = read(provenance)
        if Path(audio["video"]["path"]).name != video.name or audio["stream"] != first["audio_stream"]:
            raise ValueError("У аудио и видеопрогона разные исходные файлы или номера звуковой дорожки.")
        stamp = folder / "job.json"
        if stamp.is_file() and read(stamp)["bytes"] != audio["video"]["size"]:
            raise ValueError("Размеры исходных видео различаются. Проверь монтажную версию серии.")
    lines = data["segments"]
    if not lines or any(not (0 <= row["start"] <= row["end"] <= duration + .5)
                        or not row["speaker"] for row in lines):
        raise ValueError("Проверь реплики и таймкоды markup.json относительно начала серии.")
    return parts, detectors


def fuse(parts, folder, detector, lines, cached):
    locations = [(folder / part["folder"], part) for part in parts]
    mapping = cached.get("detectors", {}).get(detector)
    if mapping is None:
        mapping = global_ids(locations, detector, cached.get("face_distance", .45))
    tracks, identities = [], {}
    for index, (part_dir, part) in enumerate(locations):
        local = {int(k): v for k, v in mapping[part_dir.name].items()}
        rows = read(part_dir / detector / "av_tracks.json")
        if set(local) != set(range(len(rows))) or any(type(v) is not int or v < 0 for v in local.values()):
            raise ValueError(f"{part_dir}/{detector}: таблица общих ID не совпадает с треками.")
        offset = round(part["start"] * FPS)
        end = parts[index + 1]["start"] if index + 1 < len(parts) else part["start"] + part["duration"]
        for i, row in enumerate(rows):
            start = offset + row["f0"]
            identities[len(tracks)] = local[i]
            tracks.append({"f0": start, "scores": row["scores"][:max(0, round(end * FPS) - start)]})
    faces = {i: face for i, face in line_faces(lines, tracks, identities).items()
             if lines[i]["end"] > lines[i]["start"]}
    result, changes = relabel(lines, faces)
    return result, faces, {"total": len(lines), "with_active_face": len(faces), "changed": changes}


def score_reference(reference, episode, methods):
    record = read(reference)["episodes"][episode]
    rows = [r for r in record["rows"] if r["text_verified"] and not r["overlap"]]
    if not rows:
        raise ValueError(f"{episode}: в MELD нет проверенных реплик без перекрытий.")
    results, details = {}, [dict(utterance=r["utterance"], dialogue=r["dialogue"],
                                 start=r["start"], end=r["end"], speaker=r["speaker"]) for r in rows]
    for name, lines in methods.items():
        turns = meld.combine_turns([(r["start"], r["end"], r["speaker"]) for r in lines])
        guessed = [meld.guess_speaker(r, turns) for r in rows]
        if name == "audio":
            # ID space is fixed: the new method only reassigns existing audio IDs.
            mapping = meld.map_speakers([dict(r, predicted_id=g[0]) for r, g in zip(rows, guessed)])
        correct = 0
        gained = lost = 0
        for row, (speaker, status) in zip(details, guessed):
            ok = status == "assigned" and mapping.get(speaker) == row["speaker"]
            row[name + "_id"] = speaker
            row[name + "_result"] = ("correct" if ok else "wrong") if status == "assigned" else status
            correct += ok
            if name != "audio":
                was_ok = row["audio_result"] == "correct"
                gained += ok and not was_ok
                lost += was_ok and not ok
        results[name] = dict(correct=correct, evaluated=len(rows), accuracy_pct=round(100 * correct / len(rows), 2),
                             gained=gained, lost=lost)
    return {"episode": episode, "mapping": mapping, "methods": results}, details


def table_file(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def clock_time(seconds):
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes:02d}:{seconds:02d}"


def comparison_html(path, folder, parts, detectors, rows, stats, scores, cached):
    previews = {}
    for part in parts:
        for detector in detectors:
            sub = folder / part["folder"] / detector
            stamp = sub / "face_ids_global.json"
            ids = cached.get("detectors", {}).get(detector, {}).get(part["folder"])
            if ids is not None and (sub / "preview_global.mp4").is_file() and stamp.is_file() and read(stamp) == ids:
                previews[sub] = (sub / "preview_global.mp4", "рамки · общие ID")
            elif (sub / "preview.mp4").is_file():
                previews[sub] = (sub / "preview.mp4", "рамки · локальные ID")

    def clips(row, detector=None):
        links = []
        for index, part in enumerate(parts):
            start = part["start"]
            next_start = parts[index + 1]["start"] if index + 1 < len(parts) else start + part["duration"]
            a, b = max(row["start"], start), min(row["end"], start + part["duration"], next_start)
            if a >= b:
                continue
            sub = folder / part["folder"]
            clip, label = sub / "clip.mp4", clock_time(a)
            if detector:
                if sub / detector not in previews:
                    continue
                clip, label = previews[sub / detector]
            href = quote(os.path.relpath(clip, folder / "fusion").replace(os.sep, "/"))
            links.append(f'<a href="{href}#t={a-start:.3f},{b-start:.3f}">{label} ▶</a>')
        return " ".join(links)

    content = []
    for row in rows:
        changed = any(row[d] != row["audio"] for d in detectors)
        cells = []
        for d in detectors:
            face = row[d + "_face"]
            note = f"Лицо {face}" if face != "" else "Нет уверенной привязки"
            css = ' class="change"' if row[d] != row["audio"] else ""
            cells.append(f'<td{css}>{escape(row[d])}<small>{note}</small><small>{clips(row, d)}</small></td>')
        content.append(f'<tr data-change="{int(changed)}"><td>{clips(row)}</td><td>{escape(row["text"])}</td>'
                       f'<td>{escape(row["audio"])}</td>{"".join(cells)}</tr>')
    summaries = "".join(f'<li>{d.upper()} · активное лицо у {stats[d]["with_active_face"]} из {len(rows)} '
                        f'реплик, изменён ID у {stats[d]["changed"]}.</li>' for d in detectors)
    metric = ""
    if scores:
        metric = '<h2>MELD · точность по репликам</h2><ul>' + "".join(
            f'<li>{name.upper()} · {m["correct"]}/{m["evaluated"]} ({m["accuracy_pct"]:.2f} %)'
            + (f', исправлено {m["gained"]}, испорчено {m["lost"]}' if name != "audio" else "") + "</li>"
            for name, m in scores["methods"].items()
        ) + '</ul><p>Общие реплики без перекрытий. Соответствие ID персонажам подобрано по аудиоварианту на этой выборке.</p>'
    page = """<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MediaDub · сравнение говорящих</title><style>
body{font:16px/1.45 system-ui;color:#172734;background:#fafbf9;margin:auto;max-width:1260px;padding:1rem}
h1{font-size:1.55rem} h2{font-size:1.1rem} video{display:block;width:min(100%,490px);background:#172734;margin:1rem 0}
table{width:100%;border-collapse:collapse;background:white}td,th{padding:.55rem;border-bottom:1px solid #d5dad8;text-align:left;vertical-align:top}
small{display:block;color:#546470}.change{background:#ffefd2;font-weight:650}a{white-space:nowrap;color:#005777}
.diff tr[data-change="0"]{display:none}.table{overflow:auto}label{display:block;margin:1rem 0}</style>"""
    page += f'<h1>{escape(Path(parts[0]["video"]).stem)}</h1><ul>{summaries}</ul>{metric}'
    page += '<video controls preload="none" aria-label="Просмотр реплики"></video><label><input id="filter" type="checkbox"> Только изменения ID</label>'
    page += '<div class="table"><table><thead><tr><th>Видео</th><th>Реплика</th><th>Только аудио</th>'
    page += "".join(f'<th>Аудио + {d.upper()}</th>' for d in detectors)
    page += '</tr></thead><tbody>' + "".join(content) + '</tbody></table></div>'
    page += """<script>
const player = document.querySelector('video');
document.querySelector('#filter').onchange = e => document.body.classList.toggle('diff', e.target.checked);
document.querySelector('tbody').onclick = e => {
  const link = e.target.closest('a');
  if (!link || e.ctrlKey || e.metaKey || e.shiftKey) return;
  e.preventDefault();
  player.src = link.href;
  player.scrollIntoView({block:'nearest'});
  player.play().catch(() => {});
};
</script></html>"""
    path.write_text(page, encoding="utf-8")


def compare(folder, markup, reference):
    data = read(markup)
    parts, detectors = inputs(folder, markup, data)
    lines = data["segments"]
    face_file = folder / "global_faces.json"
    cached = read(face_file) if face_file.is_file() else {}
    stats, methods = {}, {"audio": lines}
    rows = [dict(id=line["id"], start=line["start"], end=line["end"], text=line["text"],
                 audio=line["speaker"]) for line in lines]
    for detector in detectors:
        result, faces, stats[detector] = fuse(parts, folder, detector, lines, cached)
        methods[detector] = result
        for i, row in enumerate(rows):
            row[detector], row[detector + "_face"] = result[i]["speaker"], faces.get(i, "")
    scores = None
    video = Path(parts[0]["video"]).name
    if reference is None and "friends" in video.casefold():
        for directory in ("out/friends_eval/reference", "refs/friends_meld", "friends_meld"):
            candidate = Path(directory) / "meld_reference.json"
            if candidate.is_file():
                reference = candidate
                break
    if reference:
        episode = episode_id(video)
        if not episode or "friends" not in video.casefold():
            raise ValueError("Для оценки по MELD нужно видео Friends с номером SxxExx в имени.")
        scores, details = score_reference(reference, episode, methods)
        scores["reference"] = str(reference.resolve())
    out = folder / "fusion"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as name:
        temp = Path(name)
        for detector in detectors:
            variant = dict(data, segments=methods[detector])
            if "stems" in data:
                variant["stems"] = {k: os.path.relpath(markup.parent / v, out) for k, v in data["stems"].items()}
            write(temp / f"markup_{detector}.json", variant)
        table_file(temp / "comparison.tsv", rows)
        if scores:
            table_file(temp / "meld.tsv", details)
        write(temp / "summary.json", {"audio_markup": str(markup), "video": parts[0]["video"],
                                      "detectors": stats, "meld": scores})
        comparison_html(temp / "comparison.html", folder, parts, detectors, rows, stats, scores, cached)
        for item in sorted(temp.iterdir(), key=lambda p: p.suffix == ".html"):
            item.replace(out / item.name)
        if not scores:
            (out / "meld.tsv").unlink(missing_ok=True)
    for detector, s in stats.items():
        print(f"{detector}: {s['changed']}/{len(lines)} реплик поменяли ID, у {s['with_active_face']} найдено говорящее лицо.")
    if scores:
        for name, m in scores["methods"].items():
            print(f"MELD {name}: {m['correct']}/{m['evaluated']} ({m['accuracy_pct']:.2f} %)")
    elif "friends" in video.casefold():
        print("Для оценки точности укажи --reference с путём к meld_reference.json.")
    print(out / "comparison.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video_results", type=Path, help="Папка видеопрогона с episode_summary.json")
    parser.add_argument("--markup", type=Path, required=True, help="markup.json аудиопрогона той же серии")
    parser.add_argument("--reference", type=Path, help="необязательный meld_reference.json для Friends")
    args = parser.parse_args()
    try:
        compare(args.video_results.resolve(), args.markup.resolve(), args.reference)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Ошибка сравнения: {error}\n")


if __name__ == "__main__":
    main()
