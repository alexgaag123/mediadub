from collections.abc import Callable
from urllib.request import urlopen

import psycopg

from media_dub.common import database as db
from media_dub.common.s3_sevice import S3_URL
from media_dub.pipeline.celery_app import app
from media_dub.service.schemas import HealthResponse


def check_database() -> None:
    with psycopg.connect(
        db.DATABASE_URL, connect_timeout=2, options="-c statement_timeout=2000"
    ) as connection:
        connection.execute("SELECT id FROM jobs LIMIT 1")


def check_broker() -> None:
    with app.connection_for_read(connect_timeout=2) as connection:
        connection.ensure_connection(max_retries=0)


def check_storage() -> None:
    with urlopen(f"{S3_URL}/minio/health/ready", timeout=2) as response:
        if response.status != 200:
            raise ConnectionError("MinIO is not ready")


def readiness() -> HealthResponse:
    def available(check: Callable[[], None]) -> bool:
        try:
            check()
            return True
        except Exception:
            return False

    return HealthResponse(
        postgres=available(check_database),
        rabbitmq=available(check_broker),
        minio=available(check_storage),
    )
