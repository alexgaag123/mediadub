# Диаризация MediaDub

Модуль на вход получает WAV от `POST /forward`, определяет интервалы речи и
говорящих, а затем передаёт фрагменты в существующую очередь распознавания речи.
Используются следующие модели.

| Этап | Модель |
| --- | --- |
| Локальная диаризация, окна по 60 секунд | [Nemotron 3 Diarization](https://huggingface.co/nvidia/Nemotron-3-Diarization), официальный вариант Transformers |
| Идентификация голосов между окнами | [ReDimNet2 B6-LM](https://huggingface.co/Wespeaker/wespeaker-voxceleb-redimnet2-B6-LM), косинусное сходство и кластеризация с ограничением на объединение разных говорящих одного окна |

ID `SPEAKER_00`, `SPEAKER_01` и т. д. действуют в пределах одного задания.
Порог сходства `DIARIZATION_LINK_THRESHOLD=0.65` выбран для первичной проверки.
Требуется заново измерить качество нового варианта на размеченных данных.
Вход воркера — звуковая дорожка WAV. При одновременной речи два интервала могут пересекаться.
WAV-фрагменты содержат исходный звуковой микс.

## 1. Установить зависимости на Ubuntu

Из корня репозитория.

```bash
sudo apt update
sudo apt install ffmpeg libsndfile1 sox git libpq-dev build-essential
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --frozen --python 3.13 --no-dev --group diarization
nvidia-smi
```

Зафиксированный PyTorch использует CUDA 13. Проверьте драйвер NVIDIA
(для контейнеров также нужен NVIDIA Container Toolkit).
CPU поддерживается для отладки. При указании `--device cuda` скрипт
завершится с ошибкой, если CUDA недоступна.

## 2. Подготовить веса

Можно распаковать готовый архив моделей или загрузить эти же версии с Hugging Face.
Скачивание выполняется отдельно, после чего модели работают с локальными файлами
без подключения к Hugging Face.

```bash
MODELS="$HOME/models/MediaDub-service-diarization-models"
uv run --frozen --no-dev --group diarization hf download nvidia/Nemotron-3-Diarization \
  config.json processor_config.json model.safetensors \
  --revision 52a432672732425e4c19765b9fec9b5810e6f4ba --local-dir "$MODELS/nemotron"
uv run --frozen --no-dev --group diarization hf download Wespeaker/wespeaker-voxceleb-redimnet2-B6-LM \
  config.yaml avg_model.pt \
  --revision e34354de2429a45894905bd58c24c22250485b9a --local-dir "$MODELS/redimnet2"
```

Для Nemotron используется версия с `model.safetensors` и
`processor_config.json`. Проверьте, что при распаковке присутствуют эти файлы.

## 3. Локальная проверка на RTX 3060

Укажите путь к первой серии Friends и индекс английского потока из ffprobe.

```bash
video=$(find "$HOME/Friends S01 (1994-1995) BDRip-AVC" -type f -iname '*S01E01*.mkv' -print -quit)
ffprobe -v error -select_streams a -show_entries stream=index:stream_tags=language,title -of json "$video"

MODELS="$HOME/models/MediaDub-service-diarization-models"
uv run --frozen --no-dev --group diarization python examples/run_diarization.py "$video" \
  --audio-stream 2 --device cuda --seconds 180 \
  --model-dir "$MODELS/nemotron" --embedding-dir "$MODELS/redimnet2" \
  --out out/friends_e01_diarization_test
```

Если индекс английской дорожки отличается, измените `--audio-stream`.
Для обработки всей серии уберите `--seconds 180` и укажите новый `--out`.
Для WAV-файла параметр `--audio-stream` можно опустить.

Результаты содержат:

- `source.wav` — исходная дорожка, использованная моделью.
- `segments.tsv` и `chunks.json` — интервалы в миллисекундах, ID говорящих, имена файлов.
- `diarization.rttm` — интервалы в секундах для расчёта DER на размеченном аудио.
- `00001_SPEAKER_00.wav` и остальные фрагменты — аудио для следующих этапов.
- `summary.json` — устройство, число сегментов и говорящих, время обработки.

Если задан `--start`, таймкоды относятся к извлечённому фрагменту
(смещение сохранено в summary.json).

## 4. Подключить к сервису команды

Перед запуском воркера добавьте колонку `speaker_id` в PostgreSQL
через миграцию Alembic. На уже версионированной базе администратор выполняет
из корня проекта после загрузки действующих настроек БД из окружения

```bash
uv run --frozen --no-dev --group service alembic upgrade head
```

На старой базе, созданной через `scripts/init.sql` и без таблицы
`alembic_version`, предварительно проверьте соответствие существующих таблиц
начальной миграции `2b00d0df081b`. После проверки выполните
`alembic stamp 2b00d0df081b`, затем `alembic upgrade head`.
Для новой пустой БД достаточно `alembic upgrade head`.
Новые таблицы также можно создать обновлённым `scripts/init.sql`.

Добавьте в корневой `.env` абсолютные пути (подставьте фактического пользователя).

```dotenv
DIARIZATION_MODEL_PATH=/home/alex/models/MediaDub-service-diarization-models/nemotron
REDIMNET_MODEL_PATH=/home/alex/models/MediaDub-service-diarization-models/redimnet2
DIARIZATION_LINK_THRESHOLD=0.65
```

Запускайте на ПК с NVIDIA GPU.

```bash
docker compose --env-file .env -f deployment/workers/diarization/docker-compose.yaml up -d --build
docker compose --env-file .env -f deployment/workers/diarization/docker-compose.yaml logs -f
```

Директории моделей монтируются в режиме чтения. Воркеры работают с общими
RabbitMQ, PostgreSQL и MinIO согласно существующему `.env`. Включить новый воркер
нужно вместо прежнего воркера, который слушает ту же `diarization_queue`.
Для проверки всего пайплайна через `/forward` должны быть запущены остальные
воркеры команды.

## 5. Автоматические тесты

В тестах моделей используются детерминированные ответы, SQLite и хранилище
в памяти. Проверяется нарезка реального PCM WAV, объединение ID между окнами,
пересечения речи, короткие и пустые записи, передача данных через все пять
воркеров, статусы, повторная доставка задания и откат при ошибках.
Веса, GPU, RabbitMQ и командная инфраструктура для этих тестов не требуются.
FFmpeg должен быть установлен.

```bash
uv run --frozen --group service pytest -q
uv run --frozen --group service ruff check .
uv run --frozen --group service mypy src tests
```

Тесты с настоящим PostgreSQL можно дополнительно запустить с
`TEST_POSTGRES_URL` (см. корневой README).


## Локальная проверка реализации

На RTX 3050 Ti (4 ГБ) проверены обе реальные модели с локальными весами.
На первых 125 секундах Friends S01E01 (английский поток № 2) с окнами
по 60 секунд получено 28 сегментов и 11 предварительных ID.
Обработка с загрузкой моделей заняла 57,89 с. Эти числа описывают работу
пайплайна. Качество распределения голосов нужно оценить по разметке.
Также прошли 54 автоматических теста, включая проверку метрик PostgreSQL
на локальной тестовой базе. Ruff и mypy прошли без ошибок.
Миграция проверена на базе с уже существующим сегментом.