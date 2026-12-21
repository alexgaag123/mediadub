import io
from dataclasses import dataclass

from media_dub.common.s3_sevice import get_s3_client


@dataclass(frozen=True)
class DiarizationChunk:
    start_time_ms: float
    end_time_ms: float
    wav_bytes: bytes

class DiarizationWorkerModel:
    def __init__(self):
        pass

    def diarization(self, audio_bytes: bytes) -> list[DiarizationChunk]:
        # TODO: add a real model from other team members, placeholder for now.
        result = []
        s3 = get_s3_client()

        buf1 = io.BytesIO()
        s3.download_fileobj("english-segment-voice", "example1.wav", buf1)
        result.append(
            DiarizationChunk(
                start_time_ms=float(0),
                end_time_ms=float(15000),
                wav_bytes=buf1.getvalue(),
            )
        )

        buf2 = io.BytesIO()
        s3.download_fileobj("english-segment-voice", "example2.wav", buf2)
        result.append(
            DiarizationChunk(
                start_time_ms=float(15000),
                end_time_ms=float(30000),
                wav_bytes=buf2.getvalue(),
            )
        )

        buf3 = io.BytesIO()
        s3.download_fileobj("english-segment-voice", "example3.wav", buf3)
        result.append(
            DiarizationChunk(
                start_time_ms=float(30000),
                end_time_ms=float(45000),
                wav_bytes=buf3.getvalue(),
            )
        )

        return result
