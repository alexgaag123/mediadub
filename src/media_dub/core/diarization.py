"""Audio-only speaker diarization and WAV segmentation for the dubbing worker."""

import io
import math
import os
import subprocess
import wave
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from media_dub.core.diarization_linking import SpeakerKey, link_speakers

DIAR_RATE = 16000
REFERENCE_RATE = 48000
WINDOW_SECONDS = 60
MAX_SEGMENT_SECONDS = 30
MAX_GAP_SECONDS = 0.6

Detector = Callable[[NDArray[np.float32]], list[tuple[float, float, int]]]
Embedder = Callable[[NDArray[np.float32]], NDArray[np.float32]]
Interval = tuple[int, int]


@dataclass(frozen=True)
class DiarizationChunk:
    start_time_ms: float
    end_time_ms: float
    wav_bytes: bytes
    speaker_id: str | None = None


@dataclass(frozen=True)
class LocalTurn:
    start: int
    end: int
    key: SpeakerKey


def decode_wav(audio_bytes: bytes, sample_rate: int) -> NDArray[np.int16]:
    """Convert the uploaded WAV, including multichannel or float WAV, to mono PCM16."""
    if not audio_bytes:
        raise ValueError("Empty WAV input")
    result = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-f",
            "wav",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "s16le",
            "pipe:1",
        ],
        input=audio_bytes,
        capture_output=True,
    )
    if result.returncode or not result.stdout:
        raise ValueError("Expected a valid nonempty WAV audio file")
    return np.frombuffer(result.stdout, dtype="<i2")


def encode_wav(pcm: NDArray[np.int16]) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(REFERENCE_RATE)
        file.writeframes(pcm.astype("<i2", copy=False).tobytes())
    return buffer.getvalue()


def merge_intervals(intervals: list[Interval]) -> list[Interval]:
    merged: list[Interval] = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def exclusive_intervals(own: list[Interval], others: list[Interval]) -> list[Interval]:
    remaining = merge_intervals(own)
    for start, end in merge_intervals(others):
        pieces: list[Interval] = []
        for a, b in remaining:
            if a >= end or b <= start:
                pieces.append((a, b))
            else:
                if a < start:
                    pieces.append((a, start))
                if end < b:
                    pieces.append((end, b))
        remaining = pieces
    return remaining


class DiarizationWorkerModel:
    def __init__(
        self,
        detector: Detector | None = None,
        embedder: Embedder | None = None,
        *,
        window_seconds: float = WINDOW_SECONDS,
        max_segment_seconds: float = MAX_SEGMENT_SECONDS,
        link_threshold: float | None = None,
    ) -> None:
        self.window = round(window_seconds * DIAR_RATE)
        self.max_segment = round(max_segment_seconds * DIAR_RATE)
        self.max_gap = round(MAX_GAP_SECONDS * DIAR_RATE)
        self.threshold = (
            float(os.getenv("DIARIZATION_LINK_THRESHOLD", "0.65"))
            if link_threshold is None
            else link_threshold
        )
        if self.window <= 0 or self.max_segment <= 0 or not 0 <= self.threshold <= 1:
            raise ValueError("Invalid diarization window, segment length or link threshold")
        self.device: str | None = None
        if detector is None:
            from media_dub.core.diarization_models import Nemotron, select_device

            self.device = select_device()
            detector = Nemotron(self.device)
        self.detector = detector
        self.embedder = embedder

    def _local_turns(self, audio: NDArray[np.float32]) -> list[LocalTurn]:
        turns = []
        for window_index, offset in enumerate(range(0, len(audio), self.window)):
            chunk = audio[offset : offset + self.window]
            actual_samples = len(chunk)
            if not np.any(chunk):
                continue
            # The model's feature extractor needs a minimal amount of input.
            if actual_samples < DIAR_RATE:
                chunk = np.pad(chunk, (0, DIAR_RATE - actual_samples))
            for start, end, speaker in self.detector(chunk):
                if not (math.isfinite(start) and math.isfinite(end) and speaker >= 0):
                    raise ValueError("Diarization returned an invalid speech interval")
                a = max(0, min(actual_samples, round(start * DIAR_RATE)))
                b = max(0, min(actual_samples, round(end * DIAR_RATE)))
                if b > a:
                    turns.append(LocalTurn(offset + a, offset + b, (window_index, speaker)))
        return sorted(turns, key=lambda turn: (turn.start, turn.end, turn.key))

    def _global_speakers(
        self,
        audio: NDArray[np.float32],
        turns: list[LocalTurn],
    ) -> dict[SpeakerKey, str]:
        by_speaker: dict[SpeakerKey, list[Interval]] = defaultdict(list)
        for turn in turns:
            by_speaker[turn.key].append((turn.start, turn.end))
        labels = list(by_speaker)
        if len({key[0] for key in labels}) <= 1:
            return {key: f"SPEAKER_{index:02d}" for index, key in enumerate(labels)}

        if self.embedder is None:
            from media_dub.core.diarization_models import ReDimNet2, select_device

            self.embedder = ReDimNet2(self.device or select_device())

        embeddings = []
        for key, intervals in by_speaker.items():
            overlapping = [
                interval
                for other, spans in by_speaker.items()
                if other != key and other[0] == key[0]
                for interval in spans
            ]
            clean = exclusive_intervals(intervals, overlapping) or merge_intervals(intervals)
            # Use up to 30 seconds of speech per local speaker.
            remaining = 30 * DIAR_RATE
            pieces = []
            for start, end in clean:
                count = min(end - start, remaining)
                pieces.append(audio[start : start + count])
                remaining -= count
                if not remaining:
                    break
            voice = np.concatenate(pieces)
            if len(voice) < DIAR_RATE:
                voice = np.tile(voice, math.ceil(DIAR_RATE / len(voice)))[:DIAR_RATE]
            embeddings.append(self.embedder(voice))
        return link_speakers(labels, np.stack(embeddings), self.threshold)

    def _segments(
        self,
        turns: list[LocalTurn],
        speakers: dict[SpeakerKey, str],
    ) -> list[tuple[int, int, str]]:
        by_speaker: dict[str, list[Interval]] = defaultdict(list)
        for turn in turns:
            by_speaker[speakers[turn.key]].append((turn.start, turn.end))
        result = []
        for speaker, intervals in by_speaker.items():
            other_intervals = [
                pair for other, spans in by_speaker.items() if other != speaker for pair in spans
            ]
            merged: list[Interval] = []
            for start, end in merge_intervals(intervals):
                if merged:
                    prev_start, prev_end = merged[-1]
                    gap = start - prev_end
                    if gap <= self.max_gap and not any(
                        a < start and b > prev_end for a, b in other_intervals
                    ):
                        merged[-1] = (prev_start, end)
                        continue
                merged.append((start, end))
            for start, end in merged:
                for part in range(start, end, self.max_segment):
                    result.append((part, min(part + self.max_segment, end), speaker))
        return sorted(result)

    def diarization(self, audio_bytes: bytes) -> list[DiarizationChunk]:
        pcm16 = decode_wav(audio_bytes, DIAR_RATE)
        if not np.any(pcm16):
            return []
        audio = pcm16.astype(np.float32) / np.float32(32768)
        turns = self._local_turns(audio)
        if not turns:
            return []
        speakers = self._global_speakers(audio, turns)
        reference_pcm = decode_wav(audio_bytes, REFERENCE_RATE)
        chunks = []
        ratio = REFERENCE_RATE // DIAR_RATE
        for start, end, speaker in self._segments(turns, speakers):
            a, b = start * ratio, min(end * ratio, len(reference_pcm))
            if b > a:
                chunks.append(
                    DiarizationChunk(
                        start_time_ms=round(a * 1000 / REFERENCE_RATE, 3),
                        end_time_ms=round(b * 1000 / REFERENCE_RATE, 3),
                        wav_bytes=encode_wav(reference_pcm[a:b]),
                        speaker_id=speaker,
                    )
                )
        return chunks
