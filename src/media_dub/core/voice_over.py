import math

import numpy as np
import soundfile as sf

OMNIVOICE_REPO = "k2-fsa/OmniVoice"
OMNIVOICE_REVISION = "3fc979d1cd72492cd679c5ac2611e0d7ac047ba1"


class VoiceOverWorkerModelOmniVoice:
    def __init__(self) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from omnivoice import OmniVoice
        from transformers import PreTrainedModel

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        path = snapshot_download(
            repo_id=OMNIVOICE_REPO, revision=OMNIVOICE_REVISION, ignore_patterns=["*.md", "*.png"]
        )

        if torch.cuda.get_device_capability() < (7, 0):
            setattr(PreTrainedModel, "set_use_kernels", lambda self, *args, **kwargs: None)

        self.model = OmniVoice.from_pretrained(path, device_map=self.device, dtype=dtype)

    def voice_over(
        self,
        path_to_reference: str,
        text: str,
        savepath: str,
        duration: float,
        *,
        ref_text: str,
    ) -> None:
        import torch

        if not ref_text.strip() or not text.strip():
            raise ValueError("English transcript and Russian translation must be nonempty")
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Segment duration must be positive and finite")

        rate = self.model.sampling_rate
        if not isinstance(rate, int) or rate <= 0:
            raise ValueError("OmniVoice did not provide a valid sample rate")
        frames = round(duration * rate)
        if frames < 1:
            raise ValueError("Segment is shorter than one audio sample")

        audio, source_rate = sf.read(path_to_reference, dtype="float32", always_2d=True)
        if not audio.size or not np.isfinite(audio).all() or not np.any(audio):
            raise ValueError("English reference audio must contain finite, non-silent samples")
        reference = (torch.from_numpy(audio.T.copy()), source_rate)
        with torch.inference_mode():
            waves = self.model.generate(
                text=text,
                language="Russian",
                ref_audio=reference,
                ref_text=ref_text,
                duration=duration,
                pad_duration=0.0,
            )
        if len(waves) != 1:
            raise ValueError("OmniVoice must return one waveform per segment")
        waveform = np.asarray(waves[0])
        if (
            waveform.ndim != 1
            or not waveform.size
            or not np.isfinite(waveform).all()
            or not np.any(waveform)
        ):
            raise ValueError("OmniVoice returned an invalid mono waveform")

        if np.any(waveform[frames:]):
            raise ValueError(
                f"OmniVoice output ({waveform.size / rate:.3f}s) exceeds segment duration "
                f"({duration:.3f}s)"
            )
        output = np.zeros(frames, dtype=np.float32)
        count = min(frames, waveform.size)
        output[:count] = waveform[:count]
        sf.write(savepath, output, rate, format="WAV", subtype="PCM_16")
