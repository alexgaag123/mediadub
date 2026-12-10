# Диаризация для команды MediaDub

Ветка `diarization-checkpoint` готовит реплики для перевода и озвучки из видео. Parakeet v3 даёт текст с таймкодами, Nemotron и ReDimNet2 назначают голосовые ID. SCRFD находит лица, ArcFace связывает их между сценами, а LR-ASD оценивает, кто говорит в кадре. MediaDub меняет голосовой ID реплики при достаточной поддержке из других реплик этого лица по всей серии.

В ветке `diarization-av-checkpoint` зафиксированы измерения на Friends S01E01 и код для повторения экспериментов с SCRFD, YOLO и eDIAR. [Результаты чекпоинта](README.md#результаты)

## Установка на Ubuntu с NVIDIA

Понадобятся Ubuntu 24.04 или WSL2 с доступом к NVIDIA GPU, `uv`, Git и FFmpeg. Основной аудиопайплайн и NeMo используют сборки PyTorch с CUDA 13, а SCRFD и LR-ASD работают в отдельном окружении с CUDA 12.8. Проверки в установщике выводят название GPU. При первом запуске скачиваются веса моделей. [Установка uv](https://docs.astral.sh/uv/getting-started/installation/) · [Parakeet v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)

```bash
sudo apt install git curl ffmpeg build-essential python3.12-dev libsndfile1 libgl1 libglib2.0-0
nvidia-smi
git clone --branch diarization-checkpoint --single-branch https://github.com/alexgaag123/mediadub.git
cd mediadub
bash diarization/setup.sh
```

Для уже скачанного репозитория обнови ветку через `git pull --ff-only` и выполни установщик из корня проекта.

## Один запуск от видео до разметки

```bash
video='/путь/к/серии.mkv'
.venv/bin/python diarization/run.py "$video" --audio-stream 2 --out out/episode01
```

`--audio-stream 2` выбирает глобальный поток `0:2` в проверенном издании Friends. Для своего файла проверь индекс:

```bash
ffprobe -v error -select_streams a \
  -show_entries stream=index,channels:stream_tags=language,title -of compact "$video"
```

При одной дорожке или одной английской метке `eng` скрипт может выбрать поток сам. Для проверки установки можно начать с короткого видео с диалогом. На длинной серии готовые части SCRFD сохраняются по мере обработки. Если прервать процесс, повтори ту же команду с той же папкой `--out`.

## Использовать готовую аудиоразметку или видеопрогон

Передай `--audio-markup`, если уже есть `markup.json` аудиопрогона MediaDub со стемами `vocals.wav` и `background.wav`. Можно дополнительно указать `--video-results` с папкой полного прогона SCRFD. Все входы должны относиться к той же монтажной версии и дорожке.

```bash
.venv/bin/python diarization/run.py "$video" --audio-stream 2 --out out/episode01_scrfd \
  --audio-markup /путь/к/аудиопрогону/markup.json \
  --video-results /путь/к/friends_e01_full
```

Для нового прогона SCRFD с готовым аудио укажи только `--audio-markup`. Для прогона компьютерного зрения на CPU выполни `bash experiments/video_asd/setup.sh cpu` и передай `--video-device cpu`.

## Что передать в перевод и озвучку

В примере итоговая разметка лежит в `out/episode01/dub/`. Эту папку можно передать как единое целое.

| Файл | Содержимое |
| --- | --- |
| `markup.json` | Текст, таймкоды реплик и слов, итоговые ID говорящих, пути к стемам |
| `lines.tsv` | Те же реплики для просмотра и импорта |
| `speakers.tsv` | Список голосов и длительность речи по каждому |
| `SPEAKER_*/` | WAV реплик по итоговым ID и `metadata.csv` |
| `vocals.wav`, `background.wav` | Очищенная речь и фон для синтеза и сведения |
| `diarization_summary.json` | Сколько реплик связаны с говорящими лицами и у скольких изменён ID |

Промежуточный аудиопрогон лежит в `out/episode01/audio/selected/`, видео с рамками лиц открывается из `out/episode01/video/index_global.html`. Если переданы готовые результаты, путь к ним задаётся аргументами запуска. Скрипты оценки MELD и сравнения с eDIAR описаны в документации экспериментов. [SCRFD и YOLO](../experiments/video_asd/README.md) · [eDIAR](../experiments/ediar/README.md)
