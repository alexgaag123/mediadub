# Service Checkpoint

## Давайте сначала посмотрим на общую архетиктуру этого поделия:
Т.к. моделей в пайплайне планируется использвать много, они разные и тяжелые, и обработка не всегда последовательна (Иногда выход одной модели генерирует несколько новых входов), было решено делать то, что изображено на картинках.

![Общая архитектура](images/1.jpg)
![ML pipeline](images/2.jpg)
![Архитектура конкретного этапа - воркер ыодного ттпа слушают одну очередь, воркеры, например, с другой моделью - сидят на другой](images/3.jpg)
![Дизайн отдельно взятого воркера](images/4.jpg)

## PostgreSQL, RabbitMQ и MinIO

Скопируйте `.env.example` в `.env` в корне проекта и заполните настройки из
раздела «API и авторизация». Для запуска в Docker укажите в `IP` адрес
приватного интерфейса хоста, доступный из контейнеров. Адрес `127.0.0.1`
внутри контейнера ведёт к нему самому. Серверы публикуют порты на этом же
адресе, поэтому ограничьте доступ доверенной сетью.

Запустите зависимости из корня проекта.

```bash
for service in postgres rabbitmq minio; do
  docker compose --env-file .env -f "deployment/server/$service/docker-compose.yaml" up -d
done
```

В данной архитектуре, воркеров можно запускать на наших личных пк. Они слушают очередь, производят вычисления, обновляют базу/хранилище и записывают новое сообщение в очередь. На серверной части лежат только сервисы запущенные выше.

Так же, по очевидным причинам, на удаленном сервере должен быть развернут FastAPI сервис, но он также легковесный (по сравнению с гпу вычислениями), так что это не вызывает трудностей.

Как разворачивать все остальное, описано в ./deployment/HOW_TO.md
Достаточно примитивно, просто docker-compose up желаемого воркера или FastAPI сервиса.

## Состояние моделей

ASR использует Cohere Transcribe 2.0. [Инструкция по запуску воркера](deployment/HOW_TO.md).
Диаризация пока возвращает тестовые сегменты вместо нарезки входного аудио.

Озвучка использует `k2-fsa/OmniVoice` с английской записью и расшифровкой ASR
в качестве референса голоса. [Проверка одной реплики на CPU](deployment/HOW_TO.md#озвучка)
и [оценка готовой озвучки](notebooks/README.md#метрики-для-готовой-озвучки).

## API и авторизация

Сервис рассчитан на одну учётную запись команды. В корневом `.env` задайте
`API_USERNAME`, `API_PASSWORD` и независимый случайный `JWT_SECRET` длиной
не менее 32 байт. Для генерации секрета подойдёт `openssl rand -hex 32`.
Не добавляйте `.env` в Git. Заполните пароли PostgreSQL, RabbitMQ и MinIO
и ключи доступа MinIO. Настройте таблицы, очереди и бакеты по
[инструкции развёртывания](deployment/HOW_TO.md).

Запустите API из корня проекта и откройте [Swagger UI](http://127.0.0.1:8000/docs).

```bash
docker compose --env-file .env -f deployment/service/docker-compose.yaml up -d --build
```

Пример для Bash. Введите логин и пароль от общей учётной записи.
Для запросов за пределами локальной машины используйте HTTPS.

```bash
BASE=http://127.0.0.1:8000
curl -fsS "$BASE/health"
TOKEN=$(python3 -c 'import getpass,json,sys; print("Логин",file=sys.stderr); print(json.dumps({"username":input(), "password":getpass.getpass()}))' \
  | curl -fsS -H 'Content-Type: application/json' --data-binary @- "$BASE/token" \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["access_token"])')
curl -fsS -H "Authorization: Bearer $TOKEN" -F 'file=@sample.wav;type=audio/wav' "$BASE/forward"
curl -fsS -H "Authorization: Bearer $TOKEN" "$BASE/history?status=finished&limit=20&offset=0"
curl -fsS "$BASE/stats"
```

- `POST /token` принимает JSON с полями `username` и `password`. JWT (HS256)
  действует один час. В Swagger нажмите **Authorize** и вставьте значение
  `access_token`. При неверных данных сервис отвечает 401, без настроек авторизации — 503.
- `GET /history` требует JWT. Порядок от новых заданий к старым, фильтр
  `status` принимает `pending`, `in-progress`, `finished` или `failed`.
  `limit` от 1 до 100, `offset` от 0. Поле `total` учитывает фильтр.
  **DELETE /history очищает историю всей команды.**
- `GET /health` проверяет таблицу заданий PostgreSQL, подключение к RabbitMQ
  и готовность MinIO. При сбое возвращает 503. Воркеры и модели эта проверка не запускает.
- `GET /stats` показывает время HTTP-запросов в миллисекундах для текущего процесса.
  В `stages` попадают только успешно завершённые этапы с корректными временными отметками.
  `count`, `avg_seconds` и `p95_seconds` считаются для каждого этапа отдельно.
  `diarization`, `processing_segments` и `merge` относятся к заданиям,
  `asr`, `translation` и `voice_over` — к сегментам.

Тесты API без GPU и внешних сервисов

```bash
uv run --locked --group service --group dev pytest tests
```

Если задать `TEST_POSTGRES_URL` (URL SQLAlchemy с префиксом `postgresql+psycopg://`),
этот же запуск проверит агрегацию и p95 в PostgreSQL. Тест использует временные
таблицы в схеме `pg_temp`. Без переменной он пропускается.
