import logging

from celery.signals import worker_process_init

import media_dub.common.database as db
from media_dub.common.s3_sevice import load_text_from_s3, save_text_to_s3
from media_dub.pipeline.celery_app import app


@worker_process_init.connect
def init(**kwargs):
    from media_dub.core.translation import TranslationWorkerModelNLLB200

    app.logger = logging.getLogger(__name__)
    app.translation_model = TranslationWorkerModelNLLB200()
    app.logger.info("Loaded NLLB-200")

@app.task(name="media_dub.stage_translation", queue="translation_queue", acks_late=True)
def translation_task(segment_id: int) -> int:
    try:
        worker_model = getattr(app, "translation_model", None)

        if worker_model is None:
            raise RuntimeError("Model was not initialised")

        downloaded_str = load_text_from_s3("english-text", str(segment_id) + ".txt")

        app.logger.info(f"Translate: {downloaded_str}")

        with db.get_db_session() as session:
            db.set_segment_stage_started_time(session, db.SegmentStageType.TRANSLATION, segment_id)
            db.update_segment_stage_status(session, db.SegmentStageType.TRANSLATION,
                                   segment_id, db.WorkStatus.IN_PROGRESS)

        translated_text = worker_model.translate(downloaded_str)

        app.logger.info(f"Result: {translated_text}")

        save_text_to_s3("russian-text", str(segment_id) + ".txt", translated_text)

        with db.get_db_session() as session:
            db.set_segment_stage_finished_time(session, db.SegmentStageType.TRANSLATION, segment_id)
            db.update_segment_stage_status(session, db.SegmentStageType.TRANSLATION,
                                   segment_id, db.WorkStatus.FINISHED)


        return segment_id

    except Exception as e:
        app.logger.error(f"Error in translation: {e}")

        with db.get_db_session() as session:
            db.mark_job_failed_by_segment_id(session, segment_id)

        raise
