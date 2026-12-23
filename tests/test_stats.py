import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from media_dub.common import database as db
from media_dub.service import router


def test_stage_stats_postgres():
    url = os.getenv("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("Set TEST_POSTGRES_URL to check PostgreSQL percentiles")

    engine = create_engine(url, execution_options={"schema_translate_map": {None: "pg_temp"}})
    with engine.connect() as connection, Session(connection) as session:
        connection.exec_driver_sql("SET LOCAL search_path TO pg_temp")
        schema = Path(__file__).parents[1] / "scripts" / "init.sql"
        connection.exec_driver_sql(schema.read_text())
        start = datetime(2026, 1, 1, tzinfo=UTC)
        job_id = db.insert_job(session)
        for seconds, status in [
            (1, db.WorkStatus.FINISHED),
            (3, db.WorkStatus.FINISHED),
            (100, db.WorkStatus.FAILED),
            (None, db.WorkStatus.IN_PROGRESS),
        ]:
            segment_id = db.insert_segment(session, job_id, 0, 1000)
            session.add(
                db.SegmentStage(
                    segment_id=segment_id,
                    stage=db.SegmentStageType.ASR,
                    status=status,
                    started_at=start,
                    finished_at=start + timedelta(seconds=seconds) if seconds is not None else None,
                )
            )
        session.add(
            db.JobStage(
                job_id=job_id,
                stage=db.JobStageType.MERGE,
                status=db.WorkStatus.FINISHED,
                started_at=start,
                finished_at=start + timedelta(seconds=4),
            )
        )
        session.flush()
        stages = router.get_service_stats(session).stages
        assert stages["asr"].model_dump() == {
            "count": 2,
            "avg_seconds": 2.0,
            "p95_seconds": 2.9,
        }
        assert stages["merge"].p95_seconds == 4
    engine.dispose()
