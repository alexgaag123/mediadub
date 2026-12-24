import logging
import tempfile
from pathlib import Path

from celery.signals import worker_process_init

import media_dub.common.database as db
from media_dub.common.s3_sevice import get_s3_client, load_text_from_s3
from media_dub.pipeline.celery_app import app

logger = logging.getLogger(__name__)


@worker_process_init.connect
def init(**kwargs):
    try:
        from media_dub.core.voice_over import VoiceOverWorkerModelOmniVoice

        logger.info("Loading OmniVoice")
        app.voice_over_model = VoiceOverWorkerModelOmniVoice()
    except Exception as error:
        logger.exception("Cannot start voice-over worker: OmniVoice failed to load")
        # Celery logs ordinary signal handler exceptions and continues starting the worker.
        raise SystemExit(1) from error


@app.task(name="media_dub.stage_voice_over", queue="voice_over_queue", acks_late=True)
def voice_over_task(segment_id: int) -> int:
    try:
        worker_model = getattr(app, "voice_over_model", None)
        if worker_model is None:
            raise RuntimeError("Model was not initialised")

        with db.get_db_session() as session:
            segment = db.get_segment_by_id(session, segment_id)
            if segment is None:
                raise ValueError(f"Segment {segment_id} not found")
            duration = float(segment.end_time - segment.start_time) / 1000
            db.set_segment_stage_started_time(session, db.SegmentStageType.VOICE_OVER, segment_id)
            db.update_segment_stage_status(
                session, db.SegmentStageType.VOICE_OVER, segment_id, db.WorkStatus.IN_PROGRESS
            )

        text_key = f"{segment_id}.txt"
        ref_text = load_text_from_s3("english-text", text_key).strip()
        if not ref_text:
            raise ValueError(f"English transcript is empty for segment {segment_id}")
        text = load_text_from_s3("russian-text", text_key).strip()
        if not text:
            raise ValueError(f"Russian translation is empty for segment {segment_id}")

        audio_key = f"{segment_id}.wav"
        s3 = get_s3_client()
        with tempfile.TemporaryDirectory() as work:
            reference = str(Path(work) / "reference.wav")
            output = str(Path(work) / "dubbed.wav")
            s3.download_file("english-segment-voice", audio_key, reference)
            logger.info("Synthesizing segment %s (%.3fs)", segment_id, duration)
            worker_model.voice_over(reference, text, output, duration, ref_text=ref_text)
            s3.upload_file(output, "russian-segment-voice", audio_key)

        with db.get_db_session() as session:
            db.set_segment_stage_finished_time(session, db.SegmentStageType.VOICE_OVER, segment_id)
            db.update_segment_stage_status(
                session, db.SegmentStageType.VOICE_OVER, segment_id, db.WorkStatus.FINISHED
            )
        return segment_id
    except Exception:
        logger.exception("Voice-over failed for segment %s", segment_id)
        with db.get_db_session() as session:
            db.mark_job_failed_by_segment_id(session, segment_id)
        raise
