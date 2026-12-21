import io
from dataclasses import dataclass

from pydub import AudioSegment


@dataclass(frozen=True)
class AudioChunk:
    segment_id: int
    start_time_ms: float
    end_time_ms: float
    wav_bytes: bytes


class AudioMerger:
    def __init__(self, frame_rate: int = 44100, output_format: str = "wav"):
        self.frame_rate = frame_rate
        self.output_format = output_format

    def merge(self, segments: list[AudioChunk]) -> bytes:
        if not segments:
            raise ValueError("Segments list cannot be empty")

        duration_ms = max(seg.end_time_ms for seg in segments)
        final_track = AudioSegment.silent(
            duration=float(duration_ms),
            frame_rate=self.frame_rate,
        )

        for seg in segments:
            seg_buffer = io.BytesIO(seg.wav_bytes)
            audio = AudioSegment.from_wav(seg_buffer).set_frame_rate(self.frame_rate)
            final_track = final_track.overlay(audio, position=float(seg.start_time_ms))

        out_buffer = io.BytesIO()
        final_track.export(out_buffer, format=self.output_format)
        return out_buffer.getvalue()
