# Примеры
Запускать из корня проекта, .env файл лежит там же.

Для всех примеров нужен
```bash
uv sync
```


### Пример работы с базой данных.
Описание таблиц и типов можно найти  scripts/init.sql
```bash
uv run --env-file .env python ./examples/db_test.py
```


### Пример работы с s3 хранилищем.
```bash
uv run --env-file .env python ./examples/s3_upload_download.py
uv run --env-file .env python ./examples/s3_upload_download_as_string.py
```

## Примеры запуска этапов пайплайна
После сабмита в консоли будет напечатана ссылка. После завершения обработки, по ней будет доступен артефакт.
### Перевод 

Группа зависимостей
```bash
uv sync --group translation
```

Сначала необходимо запустить celery воркера, который будет слушать очередь задач на перевод, читать файл из хранилища, засылать его строки в модель на перевод, сохранять новый файл. В процессе также обновлять статусы бд. Делается это следующей командой.
```bash
WORKER_TYPE="translation" uv run --group translation --env-file .env  celery -A media_dub.pipeline.celery_app worker -Q translation_queue -P solo -l info -n translation@%h
``` 
  Теперь, в другом терминале можно отправить задачу на первод.
```bash
uv run --env-file .env python ./examples/translation.py
```

### Озвучка

Подготовьте `examples/sample_audio.wav` с одной английской репликой,
`examples/sample_audio.txt` с её расшифровкой и `examples/sample_translation.txt`
с русским переводом. Тексты должны быть в UTF-8.

Запустите воркеры озвучки и сборки в отдельных терминалах.

```bash
WORKER_TYPE=voice-over uv run --locked --group voice-over --env-file .env \
  celery -A media_dub.pipeline.celery_app worker -Q voice_over_queue -P solo -l info
```

```bash
WORKER_TYPE=audio-merge uv run --locked --group audio-merge --env-file .env \
  celery -A media_dub.pipeline.celery_app worker -Q merge_queue -P solo -l info
```

В третьем терминале запустите пример. Он озвучит вход дважды, разместит обе копии
на общей дорожке с паузой в полсекунды и напечатает временную ссылку на WAV.

```bash
uv run --locked --env-file .env python examples/voice_merge.py
```

Для проверки модели на CPU вызовите рабочий класс напрямую по
[инструкции](../deployment/HOW_TO.md#озвучка).

### Запуск FastAPI сервиса для локального дебага:

```bash
uv run --env-file .env uvicorn media_dub.service.main:app --port 8898 --host 0.0.0.0
```





