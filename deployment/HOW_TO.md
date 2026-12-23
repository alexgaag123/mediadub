# Перед началом:
Убедитесь, что у вас развернуты (как-то) БД, S3 хранилище и брокер сообщений, а креды к ним указаны в .env.
В базе должны быть созданы таблицы из scripts/init.sql
В брокере должны быть следующие очереди:
- diarization_queue
- asr_queue
- translation_queue
- voice_over_queue
- merge_queue


В S3 должны быть следущие бакеты:
- english-audio
- english-segment-voice
- english-text
- russian-text
- russian-segment-voice
- merged-audio

По хорошему, и бакеты, и очереди, должны настаиваться в отдельном скрипте, но мне пока не до этого.

# Как запустить в контенерах:

## Воркер ответственный за озвучку
```bash
docker compose -f deployment/workers/voice-over/docker-compose.yaml up -d --build
```

## Воркер ответственный за перевод
```bash
docker compose -f deployment/workers/translation/docker-compose.yaml up -d --build
```

## Воркер ответственный за соединение итогового аудио
```bash
docker compose -f deployment/workers/merge/docker-compose.yaml up -d --build
```

## Диаризация

Подготовьте модели, выполните миграцию БД и заполните пути в .env по [инструкции](DIARIZATION.md).
```bash
docker compose --env-file .env -f deployment/workers/diarization/docker-compose.yaml up -d --build
```

## Распознавание речи (ASR)

Для запуска через Compose нужны GPU NVIDIA, драйвер с поддержкой CUDA 13.0
и NVIDIA Container Toolkit. В корневом файле `.env` укажите в `ASR_MODEL_PATH`
абсолютный путь к локальному каталогу весов [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0).
Каталог должен быть доступен для чтения пользователю контейнера. Compose
монтирует его в `/models/cohere` только для чтения.

Из корня проекта выполните

```bash
docker compose --env-file .env -f deployment/workers/asr/docker-compose.yaml up -d --build
```

## Сервис
```bash
docker compose -f deployment/service/docker-compose.yaml up -d --build
```
После того как сервис запустится, можно перейти по 127.0.0.1:8000/docs (или по IP виртуалки где он развернут), там будет описание ручек