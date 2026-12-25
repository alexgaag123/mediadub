import io
import logging
import wave
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from celery.canvas import _chain
from celery.concurrency import solo
from celery.utils.dispatch import Signal
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from media_dub.common import database as db
from media_dub.common import s3_sevice
from media_dub.core import voice_over
from media_dub.core.diarization import DiarizationWorkerModel, encode_wav
from media_dub.core.merge import AudioMerger
from media_dub.pipeline import workflow
from media_dub.pipeline.celery_app import app
from media_dub.pipeline.stage_asr import tasks as asr
from media_dub.pipeline.stage_diarization import tasks as diar
from media_dub.pipeline.stage_merge import tasks as merge
from media_dub.pipeline.stage_translation import tasks as translation
from media_dub.pipeline.stage_voice_over import tasks as voice


class MemoryStorage:
    def __init__(self):
        self.objects: dict[tuple[str, str], bytes] = {}

    def upload_fileobj(self, Fileobj, Bucket, Key, ExtraArgs=None):
        self.objects[Bucket, Key] = Fileobj.read()

    def download_fileobj(self, Bucket, Key, Fileobj):
        Fileobj.write(self.objects[Bucket, Key])

    def upload_file(self, Filename, Bucket, Key):
        self.objects[Bucket, Key] = Path(Filename).read_bytes()

    def download_file(self, Bucket, Key, Filename):
        Path(Filename).write_bytes(self.objects[Bucket, Key])

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[Bucket, Key] = Body

    def delete_object(self, Bucket, Key):
        self.objects.pop((Bucket, Key), None)

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Bucket, Key])}


@pytest.fixture
def storage(monkeypatch, tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'workers.sqlite'}")
    db.Base.metadata.create_all(engine)
    monkeypatch.setattr(db, "SessionLocal", sessionmaker(bind=engine))
    store = MemoryStorage()
    for module in (s3_sevice, workflow, diar, asr, voice, merge):
        monkeypatch.setattr(module, "get_s3_client", lambda: store)
    monkeypatch.setattr(app, "logger", logging.getLogger("worker-test"), raising=False)
    yield store
    engine.dispose()


@pytest.fixture
def job(storage, monkeypatch):
    # Submit through the real workflow, without publishing to the team's broker.
    publish = Mock()
    monkeypatch.setattr(_chain, "apply_async", publish)
    audio = encode_wav(np.full(48000 * 3, 3000, dtype=np.int16))
    with db.get_db_session() as session:
        job_id = workflow.submit_file_for_dub(session, audio)
    publish.assert_called_once()
    assert storage.objects["english-audio", f"{job_id}.wav"] == audio
    return job_id


@pytest.fixture
def diar_model(monkeypatch):
    detector = Mock(return_value=[(0.25, 0.75, 0), (1.25, 2.0, 1)])
    model = DiarizationWorkerModel(detector=detector)
    monkeypatch.setattr(app, "model", model, raising=False)
    return detector


def assert_failed(job_id):
    with db.get_db_session() as session:
        record = session.get(db.Job, job_id)
        assert record.status == db.WorkStatus.FAILED
        assert record.finished_at
        assert all(
            stage.status in (db.WorkStatus.FAILED, db.WorkStatus.FINISHED)
            for stage in record.job_stages
        )
        for segment in record.segments:
            assert all(
                stage.status in (db.WorkStatus.FAILED, db.WorkStatus.FINISHED)
                for stage in segment.segment_stages
            )


def test_diarization_persists_speakers_and_reuses_committed_segments(job, diar_model, storage):
    ids = diar.diarization_task.run(job)
    assert len(ids) == 2
    assert diar.diarization_task.run(job) == ids
    diar_model.assert_called_once()
    with db.get_db_session() as session:
        segments = list(session.scalars(select(db.Segment).order_by(db.Segment.id)))
        assert [s.id for s in segments] == ids
        assert [(s.start_time, s.end_time, s.speaker_id) for s in segments] == [
            (250, 750, "SPEAKER_00"),
            (1250, 2000, "SPEAKER_01"),
        ]
        for segment in segments:
            assert {s.stage for s in segment.segment_stages} == set(db.SegmentStageType)
            assert all(s.status == db.WorkStatus.PENDING for s in segment.segment_stages)
            with wave.open(
                io.BytesIO(storage.objects["english-segment-voice", f"{segment.id}.wav"]), "rb"
            ) as file:
                assert file.getframerate() == 48000
                assert file.getnframes() == (segment.end_time - segment.start_time) * 48
        assert session.get(db.Job, job).status == db.WorkStatus.IN_PROGRESS
        assert (
            session.get(db.JobStage, (db.JobStageType.DIARIZATION, job)).status
            == db.WorkStatus.FINISHED
        )
        assert (
            session.get(db.JobStage, (db.JobStageType.PROCESSING_SEGMENTS, job)).status
            == db.WorkStatus.IN_PROGRESS
        )


def test_empty_diarization_marks_job_failed(job, diar_model):
    diar_model.return_value = []
    with pytest.raises(ValueError, match="No speech"):
        diar.diarization_task.run(job)
    assert_failed(job)


def test_failed_upload_rolls_back_segments(job, diar_model, storage, monkeypatch):
    original = storage.upload_fileobj

    def fail_second_upload(**kwargs):
        if kwargs["Key"] == "2.wav":
            raise OSError("upload failed")
        original(**kwargs)

    monkeypatch.setattr(storage, "upload_fileobj", fail_second_upload)
    with pytest.raises(OSError, match="upload failed"):
        diar.diarization_task.run(job)
    with db.get_db_session() as session:
        assert list(session.scalars(select(db.Segment))) == []
    assert all(bucket != "english-segment-voice" for bucket, key in storage.objects)
    assert_failed(job)


def test_all_workers_exchange_real_audio_and_metadata(job, diar_model, storage, monkeypatch):
    ids = diar.diarization_task.run(job)
    speech = Mock()
    speech.transcribe.side_effect = ["Hello!", "Goodbye!"]
    translator = Mock()
    translator.translate.side_effect = ["Привет!", "До свидания!"]
    voice_model = Mock()

    def generate(reference, text, target, duration, *, ref_text):
        assert (ref_text, text) == {
            0.5: ("Hello!", "Привет!"), 0.75: ("Goodbye!", "До свидания!")
        }[duration]
        with wave.open(reference, "rb") as file:
            assert file.getnframes() / file.getframerate() == pytest.approx(duration)
        Path(target).write_bytes(encode_wav(np.full(round(48000 * duration), 1500, dtype=np.int16)))

    voice_model.voice_over.side_effect = generate
    monkeypatch.setattr(app, "model", speech)
    monkeypatch.setattr(app, "translation_model", translator, raising=False)
    monkeypatch.setattr(app, "voice_over_model", voice_model, raising=False)
    monkeypatch.setattr(app, "merger", AudioMerger(), raising=False)

    for seg_id, english, russian in zip(
        ids, ["Hello!", "Goodbye!"], ["Привет!", "До свидания!"], strict=True
    ):
        assert asr.asr_task.run(seg_id) == seg_id
        speech.transcribe.assert_called_with(
            storage.objects["english-segment-voice", f"{seg_id}.wav"]
        )
        assert translation.translation_task.run(seg_id) == seg_id
        translator.translate.assert_called_with(english)
        assert storage.objects["russian-text", f"{seg_id}.txt"].decode() == russian
        assert voice.voice_over_task.run(seg_id) == seg_id

    assert merge.merge_task.run(ids) == job
    with wave.open(io.BytesIO(storage.objects["merged-audio", f"{job}.wav"]), "rb") as file:
        assert file.getnframes() / file.getframerate() == pytest.approx(2.0, abs=0.01)
        samples = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
        assert not np.any(samples[:1000])
        assert np.any(samples[13000:20000])
    with db.get_db_session() as session:
        record = session.get(db.Job, job)
        assert record.status == db.WorkStatus.FINISHED
        assert record.finished_at
        assert len(record.segments) == 2
        assert all(s.status == db.WorkStatus.FINISHED for s in record.job_stages)
        for seg in record.segments:
            assert seg.speaker_id
            assert all(
                s.status == db.WorkStatus.FINISHED and s.started_at and s.finished_at
                for s in seg.segment_stages
            )


@pytest.mark.parametrize("stage", ["asr", "translation", "voice_over", "merge"])
def test_worker_failure_is_recorded(stage, job, diar_model, storage, monkeypatch):
    segment_ids = diar.diarization_task.run(job)
    seg_id = segment_ids[0]
    key = f"{seg_id}.txt"
    storage.objects["english-text", key] = b"Hello"
    storage.objects["russian-text", key] = "Привет".encode()
    for sid in segment_ids:
        storage.objects["russian-segment-voice", f"{sid}.wav"] = storage.objects[
            "english-segment-voice", f"{sid}.wav"
        ]
    failing_model = Mock()
    for method in ("transcribe", "translate", "voice_over", "merge"):
        getattr(failing_model, method).side_effect = RuntimeError("model failed")
    for attribute in ("model", "translation_model", "voice_over_model", "merger"):
        monkeypatch.setattr(app, attribute, failing_model, raising=False)
    tasks = {
        "asr": (asr.asr_task, seg_id),
        "translation": (translation.translation_task, seg_id),
        "voice_over": (voice.voice_over_task, seg_id),
        "merge": (merge.merge_task, segment_ids),
    }
    task, argument = tasks[stage]
    with pytest.raises(RuntimeError, match="model failed"):
        task.run(argument)
    assert_failed(job)


def test_voice_worker_aborts_startup_when_model_load_fails(monkeypatch, caplog):
    signal = Signal()
    signal.connect(voice.init)
    monkeypatch.setattr(solo.signals, "worker_process_init", signal)
    load_model = Mock(side_effect=RuntimeError("weights missing"))
    monkeypatch.setattr(voice_over, "VoiceOverWorkerModelOmniVoice", load_model)

    with pytest.raises(SystemExit) as exc:
        solo.TaskPool()

    assert exc.value.code == 1
    assert "weights missing" in caplog.text


def test_voice_over_requires_nonempty_reference_transcript(job, diar_model, storage, monkeypatch):
    segment_id, *_ = diar.diarization_task.run(job)
    key = f"{segment_id}.txt"
    storage.objects["english-text", key] = b"  "
    storage.objects["russian-text", key] = "Привет!".encode()
    model = Mock()
    monkeypatch.setattr(app, "voice_over_model", model, raising=False)

    with pytest.raises(ValueError, match="English transcript"):
        voice.voice_over_task.run(segment_id)
    model.voice_over.assert_not_called()
    assert ("russian-segment-voice", f"{segment_id}.wav") not in storage.objects
    assert_failed(job)


def test_spawn_segments_builds_one_chain_per_segment(monkeypatch):
    segment_template = workflow.chain(
        asr.asr_task.s(), translation.translation_task.s(), voice.voice_over_task.s()
    )
    merge_signature = merge.merge_task.s()
    replace = Mock()
    monkeypatch.setattr(merge.spawn_segments, "replace", replace)
    merge.spawn_segments.run([7, 9], segment_template, merge_signature)
    parallel = replace.call_args.args[0]
    assert len(parallel.tasks) == 2
    for branch, segment_id in zip(parallel.tasks, [7, 9], strict=True):
        assert [task.task for task in branch.tasks] == [
            "media_dub.stage_asr",
            "media_dub.stage_translation",
            "media_dub.stage_voice_over",
        ]
        assert branch.tasks[0].kwargs == {"segment_id": segment_id}
    assert parallel.body.task == "media_dub.stage_merge"
