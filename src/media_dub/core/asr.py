import os
import subprocess

import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


class ASRWorkerModel:
    def __init__(self) -> None:
        checkpoint = os.getenv("ASR_MODEL_PATH", "CohereLabs/cohere-transcribe-2.0")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" else torch.float32

        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(checkpoint, dtype=dtype)
        self.model.to(device).eval()

    @staticmethod
    def _decode_audio(audio_bytes: bytes) -> np.ndarray:
        result = subprocess.run(
            [
                "ffmpeg", "-v", "error", "-f", "wav", "-i", "pipe:0",
                "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
            ],
            input=audio_bytes,
            stdout=subprocess.PIPE,
            check=True,
        )
        audio = np.frombuffer(result.stdout, dtype="<f4")
        if not audio.size or not np.isfinite(audio).all():
            raise ValueError("Expected nonempty WAV audio with finite samples")
        return audio.copy()

    @torch.inference_mode()
    def transcribe(self, audio_bytes: bytes) -> str:
        audio = self._decode_audio(audio_bytes)
        inputs = self.processor.apply_transcription_request(
            audio, language="en", transcript_mode="verbatim"
        ).to(self.model.device, dtype=self.model.dtype)
        sequences = self.model.generate(
            **inputs, do_sample=False, num_beams=1, repetition_penalty=1.1
        )
        text, = self.processor.decode(
            sequences, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"]
        )
        return text
