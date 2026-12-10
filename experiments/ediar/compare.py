"""Compare eDIAR with the saved speaker labels on identical MediaDub lines."""

import argparse
from html import escape
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1] / "diarization" / "evaluation"))
from eval_friends_meld import combine_turns, guess_speaker, map_speakers, write_table

NAMES = {"audio": "MediaDub · аудио", "scrfd": "MediaDub · аудио + SCRFD", "ediar": "eDIAR"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def as_turns(lines, name):
    return combine_turns((r["start"], r["end"], r[name]) for r in lines if r[name])


def score(lines, names, references):
    details = [dict(r) for r in references]
    metrics = {}
    for name in names:
        turns = as_turns(lines, name)
        guesses = [guess_speaker(r, turns) for r in references]
        if name != "scrfd":
            mapping = map_speakers([dict(r, predicted_id=g[0]) for r, g in zip(references, guesses)])
        correct = 0
        for row, (speaker, status) in zip(details, guesses):
            char = mapping.get(speaker)
            row[name + "_id"] = speaker
            row[name + "_character"] = char
            ok = status == "assigned" and char == row["speaker"]
            row[name + "_result"] = ("correct" if ok else "wrong") if status == "assigned" else status
            correct += ok
        metrics[name] = {"correct": correct, "evaluated": len(references),
                         "accuracy_pct": round(100 * correct / len(references), 2), "mapping": mapping}
    for i, method in enumerate(names):
        for baseline in names[:i]:
            gain = loss = 0
            for row in details:
                before = row[f"{baseline}_result"] == "correct"
                after = row[f"{method}_result"] == "correct"
                gain += after and not before
                loss += before and not after
            metrics[method][f"vs_{baseline}"] = {
                "delta_pp": round(100 * (gain - loss) / len(details), 2),
                "fixed": gain,
                "new_errors": loss,
            }
    return metrics, details


def relative_url(path, relative_to):
    return quote(os.path.relpath(path, relative_to).replace(os.sep, "/"))


def video_parts(scrfd_markup, out):
    if scrfd_markup is None:
        return []
    folder = scrfd_markup.resolve().parent.parent
    summary = folder / "episode_summary.json"
    if not summary.is_file():
        folder /= "video"
        summary = folder / "episode_summary.json"
    if not summary.is_file():
        return []
    parts = sorted(read(summary)["parts"], key=lambda part: part["start"])
    clips = []
    for i, part in enumerate(parts):
        start = part["start"]
        end = start + part["duration"]
        if i + 1 < len(parts):
            end = min(end, parts[i + 1]["start"])
        part_dir = folder / part["folder"]
        video = part_dir / "clip.mp4"
        preview = part_dir / "scrfd" / "preview_global.mp4"
        if not preview.is_file():
            preview = part_dir / "scrfd" / "preview.mp4"
        if video.is_file() or preview.is_file():
            clips.append((start, end, relative_url(video, out) if video.is_file() else None,
                          relative_url(preview, out) if preview.is_file() else None))
    return clips


def timecode(seconds):
    minutes, millis = divmod(round(seconds * 1000), 60_000)
    return f"{minutes:02d}:{millis / 1000:06.3f}"


def clip_links(start, end, parts, audio_url):
    clips = []
    for offset, finish, video, preview in parts:
        first, last = max(start, offset), min(end, finish)
        if last > first:
            clips.append((f"#t={first - offset:.3f},{last - offset:.3f}", video, preview))
    links = []
    for index, (span, video, preview) in enumerate(clips, start=1):
        suffix = f" {index}" if len(clips) > 1 else ""
        if video:
            links.append(f'<a href="{video}{span}" data-player="video">▶ Видео{suffix}</a>')
        if preview:
            links.append(f'<a href="{preview}{span}" data-player="video">▶ SCRFD{suffix}</a>')
    links.append(f'<a href="{audio_url}#t={start},{end}" data-player="audio">▶ Аудио</a>')
    return " ".join(links)


def changes_table(names, metrics):
    rows = []
    for i, method in enumerate(names):
        for baseline in names[:i]:
            change = metrics[method][f"vs_{baseline}"]
            rows.append(f'<tr><td>{NAMES[method]} к {NAMES[baseline]}</td>'
                        f'<td>{change["delta_pp"]:+.2f}</td><td>{change["fixed"]}</td>'
                        f'<td>{change["new_errors"]}</td></tr>')
    return ('<div class="table"><table><thead><tr><th>Сравнение</th><th>Разница, п. п.</th>'
            '<th>Исправлено реплик</th><th>Новых ошибок</th></tr></thead><tbody>'
            + "".join(rows) + '</tbody></table></div>')


def meld_examples(details, names, heads, audio_url, parts):
    statuses = {"correct": "Верно", "wrong": "Ошибка", "no_speaker": "Пропуск",
                "ambiguous": "Неоднозначно"}
    rows = []
    for row in details:
        results = [row[f"{name}_result"] for name in names]
        if all(r == "correct" for r in results) or "correct" not in results:
            continue
        start, end = row["start"], row["end"]
        links = clip_links(start, end, parts, audio_url)
        cells = []
        for name, result in zip(names, results):
            speaker = row[f"{name}_character"] or row[f"{name}_id"] or "—"
            cells.append(f'<td class="meld-{result}">{escape(speaker)}<small>{statuses[result]}</small></td>')
        rows.append(f'<tr><td><div class="time">{timecode(start)} – {timecode(end)}</div>'
                    f'<div class="clips">{links}</div></td><td>{escape(row.get("text", ""))}</td>'
                    f'<td>{escape(row["speaker"])}</td>{"".join(cells)}</tr>')
    if not rows:
        return "<p>На выборке MELD варианты совпали по правильности каждой реплики.</p>"
    return (f'<details open><summary>Реплики с разным результатом по MELD · {len(rows)}</summary>'
            '<div class="table"><table><thead><tr><th>Отрезок</th><th>Реплика MELD</th>'
            f'<th>Говорящий по MELD</th>{heads}</tr></thead><tbody>'
            + "".join(rows) + '</tbody></table></div></details>')


def page(lines, names, metrics, details, audio_url, parts):
    heads = "".join(f"<th>{NAMES[name]}</th>" for name in names)
    rows = []
    for r in lines:
        start, end = r["start"], r["end"]
        label = f"{timecode(start)} – {timecode(end)}"
        links = clip_links(start, end, parts, audio_url)
        ids = "".join(f'<td>{escape(r[name] or "—")}</td>' for name in names)
        rows.append(f'<tr><td><div class="time">{label}</div><div class="clips">{links}</div></td>'
                    f'<td>{escape(r["text"])}</td>{ids}</tr>')
    metrics_rows = "".join(f'<li>{NAMES[name]} · {m["correct"]} из {m["evaluated"]} '
                           f'({m["accuracy_pct"]:.2f} %)</li>' for name, m in metrics.items())
    evaluation = ""
    examples = ""
    if metrics:
        evaluation = (f"<h2>Точность по MELD</h2><ul>{metrics_rows}</ul>"
                      + changes_table(names, metrics))
        examples = meld_examples(details, names, heads, audio_url, parts)
    assigned = sum(bool(r["ediar"]) for r in lines)
    return f"""<!doctype html>
<html lang="ru"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MediaDub · сравнение с eDIAR</title>
<style>
body{{font:16px/1.45 system-ui;color:#172734;background:#fafbf9;margin:auto;max-width:1180px;padding:1rem}}
audio,video{{display:block;width:min(36rem,100%);margin:1rem 0}}
video{{max-height:46vh;background:#172734}}
[hidden]{{display:none}}
table{{width:100%;border-collapse:collapse;background:white}}
th,td{{padding:.5rem;border-bottom:1px solid #d5dad8;text-align:left;vertical-align:top}}
a{{white-space:nowrap;color:#005777}}
.time{{white-space:nowrap;font-variant-numeric:tabular-nums}}
.clips{{display:flex;flex-wrap:wrap;gap:.15rem .65rem;font-size:.88rem}}
tr.playing{{background:#e8f4f3}}
.table{{overflow:auto}}
summary{{cursor:pointer;font-weight:650;margin:1rem 0}}
small{{display:block}}
.meld-correct{{background:#e9f4e9}}
.meld-wrong,.meld-no_speaker,.meld-ambiguous{{background:#fff0eb}}
</style>
<h1>Сравнение с eDIAR</h1>
<p>eDIAR назначил говорящего у {assigned} из {len(lines)} реплик. Номера EDIAR и SPEAKER имеют собственную нумерацию.</p>
{evaluation}
<audio controls preload="none" aria-label="Прослушивание реплики"></audio>
<video controls playsinline preload="none" aria-label="Видео реплики" hidden></video>
{examples}
<h2>Все реплики MediaDub</h2>
<div class="table"><table><thead><tr><th>Отрезок</th><th>Реплика</th>{heads}</tr></thead><tbody>
{"".join(rows)}
</tbody></table></div>
<script>
const players = document.querySelectorAll('audio, video');
document.addEventListener('click', event => {{
  const link = event.target.closest('a[data-player]');
  if (!link || event.ctrlKey || event.metaKey || event.shiftKey) return;
  event.preventDefault();
  const player = document.querySelector(link.dataset.player);
  for (const other of players) {{
    if (other !== player) other.pause();
    other.hidden = other !== player;
  }}
  document.querySelector('tr.playing')?.classList.remove('playing');
  link.closest('tr').classList.add('playing');
  player.src = link.href;
  player.scrollIntoView({{block: 'nearest'}});
  player.play().catch(() => {{}});
}});
</script></html>
"""


def compare(args):
    out = args.results.resolve()
    run = read(out / "summary.json")
    audio = (args.episode / "vocals.wav").resolve(strict=True)
    if str(audio) != run["audio"]:
        raise ValueError("Укажи папку MediaDub, которую использовали для запуска eDIAR.")
    baseline = read(args.episode / "markup.json")["segments"]
    scrfd_labels = None
    names = ["audio"]
    if args.scrfd:
        scrfd = read(args.scrfd)["segments"]
        keys = ("id", "start", "end", "text")
        if [tuple(r[k] for k in keys) for r in baseline] != [tuple(r[k] for k in keys) for r in scrfd]:
            raise ValueError("Для аудио и SCRFD нужны одинаковые реплики и таймкоды.")
        scrfd_labels = [r["speaker"] for r in scrfd]
        names.append("scrfd")
    names.append("ediar")

    turns = combine_turns(read(out / "turns.json"))
    lines = []
    for i, row in enumerate(baseline):
        if row["end"] > run["audio_seconds"] + .001:
            continue
        line = {k: row[k] for k in ("id", "start", "end", "text")}
        line["audio"] = row["speaker"]
        if scrfd_labels is not None:
            line["scrfd"] = scrfd_labels[i]
        line["ediar"], line["ediar_status"] = guess_speaker(row, turns)
        lines.append(line)
    if not lines:
        raise ValueError("В выбранном интервале нет готовых реплик MediaDub.")

    metrics, details = {}, []
    if args.reference:
        match = re.search(r"S\d{2}E\d{2}", args.episode.name, re.I)
        if not match:
            raise ValueError("Номер серии должен быть в имени папки, например Friends.S01E01.")
        refs = read(args.reference)["episodes"][match[0].upper()]["rows"]
        refs = [r for r in refs if r["text_verified"] and not r["overlap"] and r["end"] <= run["audio_seconds"]]
        if not refs:
            raise ValueError("В этом интервале нет проверенных строк MELD без перекрытий.")
        metrics, details = score(lines, names, refs)
    audio_url = relative_url(audio, out)
    parts = video_parts(args.scrfd, out)
    if args.scrfd and not parts:
        print("Проверь, что рядом с папкой fusion лежат episode_summary.json и папки part_* с видео.",
              file=sys.stderr)
    with tempfile.TemporaryDirectory(dir=out) as name:
        temp = Path(name)
        write_table(temp / "comparison.tsv", list(lines[0]), lines, "\t")
        if metrics:
            write_table(temp / "meld.tsv", list(details[0]), details, "\t")
            (temp / "meld_summary.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
        (temp / "comparison.html").write_text(page(lines, names, metrics, details, audio_url, parts),
                                               encoding="utf-8")
        for artifact in temp.iterdir():
            artifact.replace(out / artifact.name)
    if not metrics:
        (out / "meld.tsv").unlink(missing_ok=True)
        (out / "meld_summary.json").unlink(missing_ok=True)
    for i, method in enumerate(metrics):
        result = metrics[method]
        print(f'{NAMES[method]} · {result["correct"]}/{result["evaluated"]} ({result["accuracy_pct"]:.2f} %)')
        for baseline in names[:i]:
            change = result[f"vs_{baseline}"]
            print(f'  К {NAMES[baseline]} · {change["delta_pp"]:+.2f} п. п., '
                  f'исправлено {change["fixed"]}, новых ошибок {change["new_errors"]}.')
    print(out / "comparison.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="Папка прогона MediaDub с markup.json")
    parser.add_argument("results", type=Path, help="Папка результата eDIAR")
    parser.add_argument("--scrfd", type=Path, help="markup_scrfd.json для той же серии")
    parser.add_argument("--reference", type=Path, help="meld_reference.json")
    args = parser.parse_args()
    try:
        compare(args)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Ошибка сравнения: {error}\n")


if __name__ == "__main__":
    main()
