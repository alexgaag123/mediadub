import io
import logging

from celery.signals import worker_process_init

import media_dub.common.database as db
from media_dub.common.s3_sevice import get_s3_client
from media_dub.core.diarization import DiarizationWorkerModel
from media_dub.pipeline.celery_app import app


@worker_process_init.connect
def init(**kwargs):
    app.logger = logging.getLogger(__name__)
    app.model = DiarizationWorkerModel()

@app.task(name="media_dub.stage_diarization", queue="diarization_queue", acks_late=True)
def diarization_task(job_id: int) -> list[int]:
    try:
        with db.get_db_session() as session:
            db.update_job_status(session, job_id, db.WorkStatus.IN_PROGRESS)
            db.update_job_stage_status(session, db.JobStageType.DIARIZATION,
                                        job_id, db.WorkStatus.IN_PROGRESS)
            db.set_job_stage_started_time(session, db.JobStageType.DIARIZATION, job_id)


        s3 = get_s3_client()

        buf = io.BytesIO()
        s3.download_fileobj("english-audio", f"{job_id}.wav", buf)

        result = app.model.diarization(buf.getvalue())

        segments_ids = []

        with db.get_db_session() as session:
            for chunk in result:
                seg_id = db.insert_segment(session, job_id, chunk.start_time_ms, chunk.end_time_ms)
                db.insert_segment_stage(session, db.SegmentStageType.ASR, seg_id)
                db.insert_segment_stage(session, db.SegmentStageType.TRANSLATION, seg_id)
                db.insert_segment_stage(session, db.SegmentStageType.VOICE_OVER, seg_id)
                s3.upload_fileobj(
                    Fileobj=io.BytesIO(chunk.wav_bytes),
                    Bucket="english-segment-voice",
                    Key=f"{seg_id}.wav",
                    ExtraArgs={"ContentType": "audio/wav"},
                )

                segments_ids.append(seg_id)

            db.update_job_stage_status(session, db.JobStageType.DIARIZATION,
                                       job_id, db.WorkStatus.FINISHED)
            db.set_job_stage_finished_time(session, db.JobStageType.DIARIZATION, job_id)
            db.update_job_stage_status(session, db.JobStageType.PROCESSING_SEGMENTS,
                                        job_id, db.WorkStatus.IN_PROGRESS)
            db.set_job_stage_started_time(session, db.JobStageType.PROCESSING_SEGMENTS, job_id)

        return segments_ids

    except Exception as e:
        app.logger.error(f"Error in diarization: {e}")

        with db.get_db_session() as session:
            db.mark_job_failed_by_job_id(session, job_id)

        raise
