import io
import logging

from celery.signals import worker_process_init

import media_dub.common.database as db
from media_dub.common.s3_sevice import get_s3_client, save_text_to_s3
from media_dub.pipeline.celery_app import app


@worker_process_init.connect
def init(**kwargs):
    from media_dub.core.asr import ASRWorkerModel

    app.logger = logging.getLogger(__name__)
    app.model = ASRWorkerModel()

@app.task(name="media_dub.stage_asr", queue="asr_queue", acks_late=True)
def asr_task(segment_id: int) -> int:
    try:
        with db.get_db_session() as session:
            db.update_segment_stage_status(session, db.SegmentStageType.ASR, segment_id,
                                           db.WorkStatus.IN_PROGRESS)
            db.set_segment_stage_started_time(session, db.SegmentStageType.ASR, segment_id)

        s3 = get_s3_client()

        buf = io.BytesIO()
        s3.download_fileobj("english-segment-voice", f"{segment_id}.wav", buf)

        result = app.model.transcribe(buf.getvalue())

        save_text_to_s3("english-text", f"{segment_id}.txt", result)

        with db.get_db_session() as session:
            db.set_segment_stage_finished_time(session, db.SegmentStageType.ASR, segment_id)
            db.update_segment_stage_status(session, db.SegmentStageType.ASR, segment_id,
                                           db.WorkStatus.FINISHED)
        return segment_id

    except Exception as e:
        app.logger.error(f"Error in ASR: {e}")

        with db.get_db_session() as session:
            db.mark_job_failed_by_segment_id(session, segment_id)

        raise
