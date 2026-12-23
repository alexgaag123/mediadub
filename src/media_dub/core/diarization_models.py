"""Model adapters for Nemotron 3 Diarization and ReDimNet2."""

import os
import sys
import types
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

NEMOTRON_REPO = "nvidia/Nemotron-3-Diarization"
NEMOTRON_REVISION = "52a432672732425e4c19765b9fec9b5810e6f4ba"
NEMOTRON_FILES = ("config.json", "processor_config.json", "model.safetensors")
REDIMNET_REPO = "Wespeaker/wespeaker-voxceleb-redimnet2-B6-LM"
REDIMNET_REVISION = "e34354de2429a45894905bd58c24c22250485b9a"
REDIMNET_FILES = ("config.yaml", "avg_model.pt")


def resolve_checkpoint(
    variable: str,
    repo: str,
    revision: str,
    files: tuple[str, ...],
) -> Path:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    if configured := os.getenv(variable):
        path = Path(configured).expanduser().resolve()
        missing = [name for name in files if not (path / name).is_file()]
        if missing:
            raise FileNotFoundError(f"{variable}={path}: missing {', '.join(missing)}")
        return path
    try:
        cached = Path(snapshot_download(repo, revision=revision, local_files_only=True))
        if all((cached / name).is_file() for name in files):
            return cached
    except LocalEntryNotFoundError:
        pass
    return Path(snapshot_download(repo, revision=revision, allow_patterns=list(files)))


def select_device() -> str:
    import torch

    requested = os.getenv("DIARIZATION_DEVICE", "auto")
    if requested not in ("auto", "cuda", "cpu"):
        raise ValueError("DIARIZATION_DEVICE must be auto, cuda or cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available for diarization")
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return requested


class Nemotron:
    """Run the official Transformers model independently for each audio window."""

    def __init__(self, device: str) -> None:
        from transformers import AutoModelForAudioFrameClassification, AutoProcessor

        model_dir = resolve_checkpoint(
            "DIARIZATION_MODEL_PATH",
            NEMOTRON_REPO,
            NEMOTRON_REVISION,
            NEMOTRON_FILES,
        )
        self.processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self.model = (
            AutoModelForAudioFrameClassification.from_pretrained(
                str(model_dir),
                local_files_only=True,
            )
            .to(device)
            .eval()
        )

    def __call__(self, samples: NDArray[np.float32]) -> list[tuple[float, float, int]]:
        import torch

        inputs = self.processor(samples, sampling_rate=16000).to(
            self.model.device,
            dtype=self.model.dtype,
        )
        with torch.inference_mode():
            logits = self.model(**inputs).logits
        segments = self.processor.extract_speaker_dict(logits, inputs.attention_mask)[0]
        return [
            (float(segment["Start"]), float(segment["End"]), int(segment["Speaker"]))
            for segment in segments
        ]


class ReDimNet2:
    """WeSpeaker voice embeddings, using only the TFMel frontend."""

    def __init__(self, device: str) -> None:
        # WeSpeaker imports all frontends eagerly. s3prl uses torchaudio APIs which
        # were removed in recent releases. ReDimNet2 uses its own TFMel frontend.
        for module, attribute in (
            ("s3prl", "S3prlFrontend"),
            ("whisper_encoder", "whisper_encoder"),
            ("w2vbert", "W2VBertFrontend"),
        ):
            name = f"wespeaker.frontend.{module}"
            if name not in sys.modules:
                stub = types.ModuleType(name)
                setattr(stub, attribute, None)
                sys.modules[name] = stub
        from wespeaker.cli.speaker import load_model_pt

        model_dir = resolve_checkpoint(
            "REDIMNET_MODEL_PATH",
            REDIMNET_REPO,
            REDIMNET_REVISION,
            REDIMNET_FILES,
        )
        self.device = device
        self.model = load_model_pt(str(model_dir)).to(device).eval()

    def __call__(self, samples: NDArray[np.float32]) -> NDArray[np.float32]:
        import torch

        with torch.inference_mode():
            waveform = torch.from_numpy(samples.copy())[None].to(self.device)
            lengths = torch.tensor([waveform.shape[1]], device=self.device)
            features, _ = self.model.frontend(waveform, lengths)
            result = self.model(features)
            embedding = result[-1] if isinstance(result, tuple) else result
            return np.asarray(embedding[0].float().cpu().numpy(), dtype=np.float32)
