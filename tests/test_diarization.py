import io
import wave
from unittest.mock import Mock

import numpy as np
import pytest

from media_dub.core.diarization import (
    DIAR_RATE,
    REFERENCE_RATE,
    DiarizationWorkerModel,
    exclusive_intervals,
)
from media_dub.core.diarization_linking import link_speakers


def wav_bytes(pcm: np.ndarray, rate: int = REFERENCE_RATE) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(rate)
        file.writeframes(np.asarray(pcm, dtype="<i2").tobytes())
    return buffer.getvalue()


def test_real_wav_slicing_and_millisecond_timestamps():
    pcm = np.arange(REFERENCE_RATE * 3, dtype=np.int16)
    detector = Mock(return_value=[(0.25, 0.75, 4), (1.25, 2.0, 0)])
    result = DiarizationWorkerModel(detector=detector).diarization(wav_bytes(pcm))
    assert detector.call_args.args[0].shape == (DIAR_RATE * 3,)
    assert [(chunk.start_time_ms, chunk.end_time_ms, chunk.speaker_id) for chunk in result] == [
        (250, 750, "SPEAKER_00"),
        (1250, 2000, "SPEAKER_01"),
    ]
    for chunk in result:
        with wave.open(io.BytesIO(chunk.wav_bytes), "rb") as file:
            assert file.getframerate() == REFERENCE_RATE
            assert file.getnchannels() == 1
            assert file.getsampwidth() == 2
            data = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
        start = round(chunk.start_time_ms * REFERENCE_RATE / 1000)
        end = round(chunk.end_time_ms * REFERENCE_RATE / 1000)
        np.testing.assert_array_equal(data, pcm[start:end])


def test_same_speaker_is_linked_across_window_with_changed_local_id():
    pcm = np.concatenate(
        [
            np.full(REFERENCE_RATE, 8000, dtype=np.int16),
            np.full(REFERENCE_RATE, -8000, dtype=np.int16),
        ]
        * 2
    )
    detector = Mock(
        side_effect=[
            [(0.1, 0.8, 0), (1.1, 1.8, 1)],
            [(0.1, 0.8, 1), (1.1, 1.8, 0)],
        ]
    )

    def embed(samples):
        return np.array([1.0, 0.0] if samples.mean() > 0 else [0.0, 1.0], dtype=np.float32)

    result = DiarizationWorkerModel(
        detector=detector,
        embedder=embed,
        window_seconds=2,
    ).diarization(wav_bytes(pcm))
    assert detector.call_count == 2
    assert [chunk.speaker_id for chunk in result] == [
        "SPEAKER_00",
        "SPEAKER_01",
        "SPEAKER_00",
        "SPEAKER_01",
    ]
    assert [chunk.start_time_ms for chunk in result] == [100, 1100, 2100, 3100]


def test_linker_keeps_similar_speakers_in_same_window_distinct():
    labels = [(0, 0), (0, 1), (1, 0), (1, 1)]
    embeddings = np.array([[1, 0], [1, 0], [1, 0], [1, 0]], dtype=np.float32)
    speakers = link_speakers(labels, embeddings, threshold=0.65)
    assert speakers[0, 0] != speakers[0, 1]
    assert speakers[1, 0] != speakers[1, 1]
    assert len(set(speakers.values())) == 2


def test_linker_supports_more_than_eight_global_speakers():
    labels = [(window, speaker) for window in range(2) for speaker in range(5)]
    speakers = link_speakers(labels, np.eye(10, dtype=np.float32), threshold=0.65)
    assert len(set(speakers.values())) == 10


def test_linker_rejects_bad_embedding():
    with pytest.raises(ValueError, match="Invalid speaker embeddings"):
        link_speakers([(0, 0), (1, 0)], np.zeros((2, 4), dtype=np.float32), 0.65)


def test_merge_split_and_keep_overlapping_speakers():
    audio = wav_bytes(np.full(REFERENCE_RATE * 6, 2500, dtype=np.int16))
    detector = Mock(
        return_value=[
            (0.0, 0.8, 0),
            (1.0, 1.5, 0),
            (1.7, 2.1, 1),
            (2.2, 4.7, 0),
            (3.0, 3.5, 1),
            (5.0, 99.0, 0),
        ]
    )
    chunks = DiarizationWorkerModel(detector=detector, max_segment_seconds=2).diarization(audio)
    speaker_a = [(c.start_time_ms, c.end_time_ms) for c in chunks if c.speaker_id == "SPEAKER_00"]
    speaker_b = [(c.start_time_ms, c.end_time_ms) for c in chunks if c.speaker_id == "SPEAKER_01"]
    assert speaker_a == [(0, 1500), (2200, 4200), (4200, 6000)]
    assert speaker_b == [(1700, 2100), (3000, 3500)]
    assert all(c.end_time_ms - c.start_time_ms <= 2000 for c in chunks)


def test_exclude_simultaneous_speech_when_extracting_voiceprints():
    assert exclusive_intervals([(0, 10), (12, 16)], [(3, 5), (8, 14)]) == [
        (0, 3),
        (5, 8),
        (14, 16),
    ]


def test_silence_returns_no_segments_without_calling_models():
    detector = Mock()
    assert (
        DiarizationWorkerModel(detector=detector).diarization(
            wav_bytes(np.zeros(REFERENCE_RATE, dtype=np.int16))
        )
        == []
    )
    detector.assert_not_called()


def test_model_can_return_no_speech():
    assert (
        DiarizationWorkerModel(detector=Mock(return_value=[])).diarization(
            wav_bytes(np.full(REFERENCE_RATE, 100, dtype=np.int16))
        )
        == []
    )


@pytest.mark.parametrize("data", [b"", b"not a wav"])
def test_invalid_input_rejected(data):
    with pytest.raises(ValueError, match="WAV"):
        DiarizationWorkerModel(detector=Mock()).diarization(data)


def test_predictions_clamped_to_short_final_window():
    source = wav_bytes(np.full(REFERENCE_RATE // 2, 2000, dtype=np.int16))
    detector = Mock(return_value=[(-0.2, 2.0, 0), (1.0, 2.0, 1)])
    (chunk,) = DiarizationWorkerModel(detector=detector).diarization(source)
    assert detector.call_args.args[0].shape == (DIAR_RATE,)
    assert (chunk.start_time_ms, chunk.end_time_ms) == (0, 500)
