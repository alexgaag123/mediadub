import sys
import wave
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture
def synth(monkeypatch, tmp_path):
    reference = tmp_path / "source.wav"
    with wave.open(str(reference), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        file.writeframes(np.full(8000, 1000, dtype="<i2").tobytes())

    backend = Mock(sampling_rate=8000)
    load = Mock(return_value=backend)
    snapshot = Mock(return_value="/cached/omni")
    monkeypatch.setitem(
        sys.modules,
        "omnivoice",
        SimpleNamespace(
            OmniVoice=SimpleNamespace(from_pretrained=load),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "huggingface_hub",
        SimpleNamespace(
            snapshot_download=snapshot,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: False),
            float32="fp32",
            float16="fp16",
            from_numpy=lambda x: x,
            inference_mode=nullcontext,
        ),
    )

    from media_dub.core.voice_over import VoiceOverWorkerModelOmniVoice

    worker = VoiceOverWorkerModelOmniVoice()
    output = tmp_path / "output.wav"

    def run():
        worker.voice_over(str(reference), "Привет", str(output), 0.5, ref_text="Hello")

    return backend, output, run, load, snapshot


def test_voice_over_cpu_produces_wav_of_expected_length(synth):
    backend, output, run, load, snapshot = synth
    backend.generate.return_value = [np.full(3900, 0.3, dtype=np.float32)]
    run()
    run()

    snapshot.assert_called_once_with(
        repo_id="k2-fsa/OmniVoice", revision="3fc979d1cd72492cd679c5ac2611e0d7ac047ba1",
        ignore_patterns=["*.md", "*.png"],
    )
    load.assert_called_once_with("/cached/omni", device_map="cpu", dtype="fp32")
    args = backend.generate.call_args.kwargs
    reference, rate = args.pop("ref_audio")
    assert rate == 16000 and reference.shape == (1, 8000)
    assert args == {
        "text": "Привет",
        "language": "Russian",
        "ref_text": "Hello",
        "duration": 0.5,
        "pad_duration": 0.0,
    }
    with wave.open(str(output), "rb") as file:
        assert (file.getnchannels(), file.getsampwidth(), file.getframerate()) == (1, 2, 8000)
        assert file.getnframes() == 4000
        samples = np.frombuffer(file.readframes(4000), dtype="<i2")
        assert np.all(samples[:3900] > 0) and not np.any(samples[3900:])


@pytest.mark.parametrize(
    "waveform, message",
    [
        (np.array([]), "invalid mono waveform"),
        (np.array([np.nan]), "invalid mono waveform"),
        (np.ones(4100), "exceeds segment duration"),
    ],
)
def test_voice_over_rejects_bad_waveform(synth, waveform, message):
    backend, output, run, _, _ = synth
    backend.generate.return_value = [waveform]

    with pytest.raises(ValueError, match=message):
        run()
    assert not output.exists()
