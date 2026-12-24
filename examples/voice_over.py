import wave
from pathlib import Path

from celery import signature

import media_dub.common.database as db
from media_dub.common.s3_sevice import (
    generate_temporary_url,
    get_s3_client,
    save_text_to_s3,
)
from media_dub.pipeline.celery_app import app

if __name__ == "__main__":
    audio = Path("examples/sample_audio.wav")
    transcript = audio.with_suffix(".txt").read_text(encoding="utf-8").strip()
    translation = audio.with_name("sample_translation.txt").read_text(encoding="utf-8").strip()
    with wave.open(str(audio), "rb") as wav:
        duration_ms = 1000 * wav.getnframes() / wav.getframerate()

    with db.get_db_session() as session:
        job_id = db.insert_job(session)
        db.insert_job_stage(session, db.JobStageType.PROCESSING_SEGMENTS, job_id)
        segment_id = db.insert_segment(session, job_id, 0, duration_ms)
        db.insert_segment_stage(session, db.SegmentStageType.VOICE_OVER, segment_id)

    get_s3_client().upload_file(str(audio), "english-segment-voice", f"{segment_id}.wav")
    save_text_to_s3("english-text", f"{segment_id}.txt", transcript)
    save_text_to_s3("russian-text", f"{segment_id}.txt", translation)

    task = signature(
        "media_dub.stage_voice_over",
        queue="voice_over_queue",
        args=(segment_id,),
        app=app,
    )
    task.apply_async().get(timeout=900)
    print(generate_temporary_url("russian-segment-voice", f"{segment_id}.wav"))
