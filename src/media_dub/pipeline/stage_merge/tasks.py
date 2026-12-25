import io
import logging

from celery import chord, signature
from celery.signals import worker_process_init

import media_dub.common.database as db
from media_dub.common.s3_sevice import generate_temporary_url, get_s3_client
from media_dub.core.merge import AudioChunk, AudioMerger
from media_dub.pipeline.celery_app import app


@worker_process_init.connect
def init(**kwargs):
    app.logger = logging.getLogger(__name__)
    app.merger = AudioMerger()

@app.task(name="media_dub.stage_merge", queue="merge_queue", acks_late=True)
def merge_task(segment_list: list[int]) -> int:
    job_id: int | None = None
    try:
        with db.get_db_session() as session:
            first_seg = db.get_segment_by_id(session, segment_list[0])
            if first_seg is None:
                raise ValueError(f"Segment {segment_list[0]} not found")
            job_id = first_seg.job_id

            db.set_job_stage_finished_time(session, db.JobStageType.PROCESSING_SEGMENTS, job_id)
            db.update_job_stage_status(session, db.JobStageType.PROCESSING_SEGMENTS,
                                        job_id, db.WorkStatus.FINISHED)

            db.update_job_stage_status(session, db.JobStageType.MERGE,
                                    job_id, db.WorkStatus.IN_PROGRESS)
            db.set_job_stage_started_time(session, db.JobStageType.MERGE, job_id)

        s3 = get_s3_client()

        chunks: list[AudioChunk] = []

        with db.get_db_session() as session:
            segments = []
            for seg_id in segment_list:
                seg = db.get_segment_by_id(session, seg_id)
                if seg is None:
                    raise ValueError(f"Segment {seg_id} not found")
                segments.append(seg)

            for seg in segments:
                buf = io.BytesIO()
                s3.download_fileobj("russian-segment-voice", f"{seg.id}.wav", buf)
                chunks.append(
                    AudioChunk(
                        segment_id=seg.id,
                        start_time_ms=float(seg.start_time),
                        end_time_ms=float(seg.end_time),
                        wav_bytes=buf.getvalue(),
                    )
                )

        result = app.merger.merge(chunks)

        s3.upload_fileobj(
            Fileobj=io.BytesIO(result),
            Bucket="merged-audio",
            Key=f"{job_id}.wav",
            ExtraArgs={"ContentType": "audio/wav"},
        )

        with db.get_db_session() as session:
            db.update_job_stage_status(session, db.JobStageType.MERGE,
                                       job_id, db.WorkStatus.FINISHED)
            db.set_job_stage_finished_time(session, db.JobStageType.MERGE, job_id)

            db.update_job_status(session, job_id, db.WorkStatus.FINISHED)

            db.set_job_finished_time(session, job_id)
        return job_id

    except Exception as e:
        app.logger.error(f"Error in merge: {e}")
        if job_id is not None:
            with db.get_db_session() as session:
                db.mark_job_failed_by_job_id(session, job_id)

        raise


@app.task(name="media_dub.spawn_segments", queue="merge_queue", bind=True)
def spawn_segments(self, segment_ids: list[int], segment_template: dict, merge_sig: dict):
    if not segment_ids:
        app.logger.warning("Received empty segment_ids list, skipping processing")
        return []

    base_chain = signature(segment_template, app=app)
    final_merge = signature(merge_sig, app=app)

    pipelines = []
    for seg_id in segment_ids:
        branch = base_chain.clone()

        branch.tasks[0].kwargs = {"segment_id": seg_id}
        pipelines.append(branch)

    return self.replace(chord(pipelines, final_merge))
