import wave
from pathlib import Path

from celery import chord, signature

import media_dub.common.database as db
from media_dub.common.s3_sevice import (
    generate_temporary_url,
    get_s3_client,
    save_text_to_s3,
)
from media_dub.pipeline.celery_app import app


def start_dubbing_workflow(segment_ids: list[int]):
    segments = [
        signature(
            "media_dub.stage_voice_over", args=(segment_id,), queue="voice_over_queue", app=app
        )
        for segment_id in segment_ids
    ]
    merge = signature("media_dub.stage_merge", queue="merge_queue", app=app)
    return chord(segments, merge).apply_async()


if __name__ == "__main__":
    # Use the same input twice to exercise merging two separately dubbed segments.
    audio = Path("examples/sample_audio.wav")
    transcript = audio.with_suffix(".txt").read_text(encoding="utf-8").strip()
    translation = audio.with_name("sample_translation.txt").read_text(encoding="utf-8").strip()
    with wave.open(str(audio), "rb") as wav:
        duration_ms = 1000 * wav.getnframes() / wav.getframerate()

    with db.get_db_session() as session:
        job_id = db.insert_job(session)
        db.insert_job_stage(
            session, db.JobStageType.PROCESSING_SEGMENTS, job_id, db.WorkStatus.IN_PROGRESS
        )
        db.insert_job_stage(session, db.JobStageType.MERGE, job_id)
        segment_ids = []
        for start in [0.0, duration_ms + 500]:
            segment_id = db.insert_segment(session, job_id, start, start + duration_ms)
            db.insert_segment_stage(session, db.SegmentStageType.VOICE_OVER, segment_id)
            segment_ids.append(segment_id)

    s3 = get_s3_client()
    for segment_id in segment_ids:
        s3.upload_file(str(audio), "english-segment-voice", f"{segment_id}.wav")
        save_text_to_s3("english-text", f"{segment_id}.txt", transcript)
        save_text_to_s3("russian-text", f"{segment_id}.txt", translation)

    start_dubbing_workflow(segment_ids).get(timeout=900)
    print(generate_temporary_url("merged-audio", f"{job_id}.wav"))
