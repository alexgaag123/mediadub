import io

from media_dub.common.s3_sevice import get_s3_client, load_text_from_s3


class ASRWorkerModel:
    def __init__(self):
        pass

    def transcribe(self, audio_bytes: bytes) -> str:
        # TODO: add a real model from other team members, placeholder for now.

        return load_text_from_s3("english-text", "example.txt")
