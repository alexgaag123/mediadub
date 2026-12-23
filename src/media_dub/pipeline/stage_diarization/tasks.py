import io
import logging

from celery.signals import worker_process_init
from sqlalchemy import select
from sqlalchemy.orm import Session

import media_dub.common.database as db
from media_dub.common.s3_sevice import get_s3_client
from media_dub.pipeline.celery_app import app

logger = logging.getLogger(__name__)


@worker_process_init.connect
def init(**kwargs):
    from media_dub.core.diarization import DiarizationWorkerModel

    app.logger = logger
    app.model = DiarizationWorkerModel()


def completed_segments(session: Session, job_id: int) -> list[int] | None:
    # Lock only the metadata transaction, not the potentially long inference.
    # A redelivered Celery message can reuse committed segments safely.
    stage = session.get(
        db.JobStage,
        (db.JobStageType.DIARIZATION, job_id),
        with_for_update=True,
    )
    if stage is None:
        raise ValueError(f"Diarization stage not found for job {job_id}")
    if stage.status == db.WorkStatus.FAILED:
        raise ValueError(f"Diarization already failed for job {job_id}")
    if stage.status == db.WorkStatus.FINISHED:
        return list(
            session.scalars(
                select(db.Segment.id)
                .where(db.Segment.job_id == job_id)
                .order_by(db.Segment.start_time, db.Segment.id)
            )
        )
    return None


@app.task(name="media_dub.stage_diarization", queue="diarization_queue", acks_late=True)
def diarization_task(job_id: int) -> list[int]:
    segments_ids: list[int] = []
    s3 = None
    try:
        with db.get_db_session() as session:
            if (existing := completed_segments(session, job_id)) is not None:
                return existing
            db.update_job_status(session, job_id, db.WorkStatus.IN_PROGRESS)
            db.update_job_stage_status(
                session, db.JobStageType.DIARIZATION, job_id, db.WorkStatus.IN_PROGRESS
            )
            db.set_job_stage_started_time(session, db.JobStageType.DIARIZATION, job_id)

        s3 = get_s3_client()

        buf = io.BytesIO()
        s3.download_fileobj("english-audio", f"{job_id}.wav", buf)

        model = getattr(app, "model", None)
        if model is None:
            raise RuntimeError("Diarization model was not initialised")
        result = model.diarization(buf.getvalue())
        if not result:
            raise ValueError("No speech detected in the uploaded audio")

        with db.get_db_session() as session:
            if (existing := completed_segments(session, job_id)) is not None:
                return existing
            for chunk in result:
                seg_id = db.insert_segment(
                    session,
                    job_id,
                    chunk.start_time_ms,
                    chunk.end_time_ms,
                    speaker_id=chunk.speaker_id,
                )
                db.insert_segment_stage(session, db.SegmentStageType.ASR, seg_id)
                db.insert_segment_stage(session, db.SegmentStageType.TRANSLATION, seg_id)
                db.insert_segment_stage(session, db.SegmentStageType.VOICE_OVER, seg_id)
                segments_ids.append(seg_id)
                s3.upload_fileobj(
                    Fileobj=io.BytesIO(chunk.wav_bytes),
                    Bucket="english-segment-voice",
                    Key=f"{seg_id}.wav",
                    ExtraArgs={"ContentType": "audio/wav"},
                )

            db.update_job_stage_status(
                session, db.JobStageType.DIARIZATION, job_id, db.WorkStatus.FINISHED
            )
            db.set_job_stage_finished_time(session, db.JobStageType.DIARIZATION, job_id)
            db.update_job_stage_status(
                session, db.JobStageType.PROCESSING_SEGMENTS, job_id, db.WorkStatus.IN_PROGRESS
            )
            db.set_job_stage_started_time(session, db.JobStageType.PROCESSING_SEGMENTS, job_id)

        return segments_ids

    except Exception:
        logger.exception("Error in diarization for job %s", job_id)

        existing = None
        with db.get_db_session() as session:
            stage = session.get(
                db.JobStage,
                (db.JobStageType.DIARIZATION, job_id),
                with_for_update=True,
            )
            if stage is not None and stage.status == db.WorkStatus.FINISHED:
                # Another worker committed the result while this attempt was running.
                existing = completed_segments(session, job_id)
                assert existing is not None
            else:
                db.mark_job_failed_by_job_id(session, job_id)

        # The database transaction has rolled back. Remove only objects created
        # by this attempt, keeping any committed result from a concurrent worker.
        if s3 is not None:
            for segment_id in segments_ids:
                if existing is not None and segment_id in existing:
                    continue
                try:
                    s3.delete_object(Bucket="english-segment-voice", Key=f"{segment_id}.wav")
                except Exception:
                    logger.warning("Could not remove uncommitted segment %s", segment_id)

        if existing is not None:
            return existing
        raise
