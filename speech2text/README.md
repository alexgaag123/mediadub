# Подготовка звука для перевода и озвучивания

Модуль извлекает первую аудиодорожку, сохраняет полноразмерные стемы HTDemucs
и выдаёт интервалы речи FireRedVAD и текст Parakeet TDT 0.6B v3.

## Установка

Нужны Python 3.12 и FFmpeg. Из корня репозитория:

```bash
python3.12 -m venv .venv-asr
.venv-asr/bin/python -m pip install Cython packaging
.venv-asr/bin/python -m pip install -r speech2text/requirements.txt

mkdir -p data/models/htdemucs
curl -fL https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th \
  -o data/models/htdemucs/955717e8-8726e21a.th
.venv-asr/bin/hf download FireRedTeam/FireRedVAD \
  --revision 7990aaccc6b7aec1e527743bd30201f2c4a03b8c \
  --include 'VAD/*' --local-dir data/models/FireRedVAD
.venv-asr/bin/hf download nvidia/parakeet-tdt-0.6b-v3 \
  --revision 541d1f99c6b0c3cd0b11a95167540bb8edefd82b \
  --include 'parakeet-tdt-0.6b-v3.nemo' --local-dir data/models/parakeet-tdt-0.6b-v3
```

## Запуск

```bash
.venv-asr/bin/python -m speech2text input.mp4
```

FireRedVAD определяет интервалы на оригинальной дорожке. Parakeet получает
выделенный голос с добавлением 10% оригинального микса и распознаёт речь
блоками до 40 секунд. FireRedVAD работает на CPU. HTDemucs и Parakeet по
умолчанию используют CUDA. Для запуска целиком на CPU добавьте `--device cpu`.

Настройки моделей, обработки аудио, разбиения речи и выходных файлов собраны
в [`config.yaml`](config.yaml). Путь `models_dir` отсчитывается от корня проекта.
`--device` и `-o` переопределяют значения `device` и `output.directory` из YAML.

## Выходная папка

Модуль печатает путь к результату. Каждый запуск создаёт каталог вида
`out/input-a3f17c2de001` с новым случайным суффиксом. Опция `-o` задаёт
родительский каталог вместо `out`.

| Файл | Содержимое |
| --- | --- |
| `vocals.wav` | Выделенный голос |
| `background.wav` | Сумма стемов `drums`, `bass` и `other` |
| `drums.wav`, `bass.wav`, `other.wav` | Отдельные выходы HTDemucs |
| `vad.json` | `speech` — интервалы речи, `chunks` — границы блоков Cut & Merge, `forced_cuts` — вынужденные разрезы в длинных речевых участках |
| `transcript.json` | `text` — полный текст, `chunks` — те же блоки с распознанным текстом |

WAV-файлы имеют одинаковую длину и формат stereo float32, 44,1 кГц.
JSON записаны в UTF-8. Оба файла содержат `input`, `duration`, имя модели,
`model_revision` и пути к WAV в поле `stems`. Все границы указаны в секундах
от начала дорожки. При отсутствии речи стемы всё равно сохраняются,
а списки интервалов и текст остаются пустыми.
