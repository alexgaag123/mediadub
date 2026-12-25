import io

from celery import chain, signature
from sqlalchemy.orm import Session

import media_dub.common.database as db
from media_dub.common.s3_sevice import generate_temporary_url, get_s3_client
from media_dub.pipeline.celery_app import app

STAGE_ORDER = [
    db.JobStageType.DIARIZATION,
    db.JobStageType.PROCESSING_SEGMENTS,
    db.JobStageType.MERGE,
]

def submit_file_for_dub(session: Session, audio_bytes: bytes) -> int:

    job_id = db.insert_job(session, status=db.WorkStatus.PENDING)

    for stage_type in STAGE_ORDER:
        db.insert_job_stage(
            session,
            stage_type=stage_type,
            job_id=job_id,
            status=db.WorkStatus.PENDING,
        )

    session.commit()

    try:
        s3_client = get_s3_client()

        s3_client.upload_fileobj(
            Fileobj=io.BytesIO(audio_bytes),
            Bucket="english-audio",
            Key=f"{job_id}.wav",
            ExtraArgs={"ContentType": "audio/wav"},
        )

        # TODO: Add another worker for errors.

        # Pipeline overview:
        #
        #                |
        #           DIARIZATION
        #          /     |     \
        #        ASR    ASR    ASR
        #         |      |      |
        #       TRANS  TRANS  TRANS
        #         |      |      |
        #       VOICE  VOICE  VOICE
        #         \      |      /
        #        MERGE THE RESULT
        #                |
        #

        segment_template = chain(
            signature("media_dub.stage_asr", queue="asr_queue", app=app),
            signature("media_dub.stage_translation", queue="translation_queue", app=app),
            signature("media_dub.stage_voice_over", queue="voice_over_queue", app=app),
        )

        merge_sig = signature(
            "media_dub.stage_merge",
            queue="merge_queue",
            app=app,
        )

        workflow = chain(
            signature(
                "media_dub.stage_diarization",
                kwargs={"job_id": job_id},
                queue="diarization_queue",
                app=app,
            ),
            signature(
                "media_dub.spawn_segments",
                kwargs={
                    "segment_template": segment_template,
                    "merge_sig": merge_sig,
                },
                queue="merge_queue",
                app=app,
            )
        )

        workflow.apply_async()

    except Exception as e:

        db.mark_job_failed_by_job_id(session, job_id)
        session.commit()
        raise RuntimeError(f"Failed to submit job {job_id}: {e}") from e

    return job_id

def get_job_status_info(session: Session, job_id: int) -> dict | None:
    job = db.get_job_by_id(session, job_id)
    if job is None:
        return None

    unfinished = {s.stage for s in job.job_stages if s.status != db.WorkStatus.FINISHED}
    current = next((s for s in STAGE_ORDER if s in unfinished), db.JobStageType.MERGE)

    return {
        "job_id": job.id,
        "status": job.status.value,
        "current_stage": current.value,
        "submited_at": job.submited_at,
        "finished_at": job.finished_at,
    }

def get_job_stage_info(session: Session, job_id: int, stage_type: db.JobStageType) -> dict | None:
    stage = db.get_job_stage_by_id(session, stage_type, job_id)
    if stage is None:
        return None

    return {
        "job_id": stage.job_id,
        "stage": stage.stage.value,
        "status": stage.status.value,
        "started_at": stage.started_at,
        "finished_at": stage.finished_at,
    }

def get_job_result_info(session: Session, job_id: int) -> dict | None:
    job = db.get_job_by_id(session, job_id)
    if job is None:
        return None

    status = job.status

    download_url = None
    if status == db.WorkStatus.FINISHED:
        download_url = generate_temporary_url("merged-audio", f"{job_id}.wav")

    return {
        "job_id": job_id,
        "status": status.value,
        "download_url": download_url,
    }
