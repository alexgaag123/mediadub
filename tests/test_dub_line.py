import json
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import experiments.dub_line as dub_line


def test_default_model_is_omnivoice():
    args = dub_line.parser().parse_args(["line.wav", "--output", "result"])
    assert args.model == "omni"


def row(model, *, sidon=False, n=128, wer=0.1, wavlm=0.5):
    return dict(base=model, sidon=sidon, n_synth=n, n_quality=n, n_wavlm=n, wer=wer, wavlm=wavlm)


def test_auto_uses_complete_omnivoice_mode_and_ignores_other_models():
    report = {
        "sample": {"count": 128},
        "rows": [
            row("qwen", sidon=True, wer=0.01),
            row("omni", wer=0.08),
            row("omni", sidon=True, n=127, wer=0.02),
        ],
    }
    assert dub_line.select_sidon(report, "wer", "auto") == (False, 0.08)
    assert dub_line.select_sidon(report, "wer", "on") == (True, None)


def test_auto_maximizes_similarity_and_never_uses_incomplete_scores():
    rows = [
        row("omni", wavlm=0.31),
        row("omni", sidon=True, wavlm=0.56),
        dict(row("omni", wavlm=0.91), n_wavlm=3),
    ]
    report = {"sample": {"count": 128}, "rows": rows}
    assert dub_line.select_sidon(report, "wavlm", "auto") == (True, 0.56)
    with pytest.raises(ValueError, match="полного покрытия"):
        dub_line.select_sidon(dict(report, rows=rows[2:]), "wavlm", "auto")


def test_auto_accepts_russian_benchmark_schema():
    report = {
        "expected": 12,
        "sidon": True,
        "rows": [
            {"key": "omni", "synthesized": 12, "ecapa": 0.73, "ecapa_n": 12},
        ],
    }
    assert dub_line.select_sidon(report, "ecapa", "auto") == (True, 0.73)


def test_wer_and_cer_keep_russian_letters_and_remove_punctuation():
    result = dub_line.error_rates("Привет, Ёж!", "привет еж")
    assert result == {"wer": 0.0, "cer": 0.0}
    assert dub_line.error_rates("привет мир", "привет")["wer"] == 0.5


def test_parse_timestamp_and_order():
    assert dub_line.parse_timestamp("00:01:02.500") == 62.5
    assert dub_line.parse_timestamp("1:02,5") == 62.5
    assert dub_line.parse_timestamp("1.5") == 1.5
    with pytest.raises(ValueError):
        dub_line.parse_timestamp("0:73")


def test_auto_falls_back_to_cpu_without_cuda():
    unavailable = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    assert dub_line.choose_device("auto", unavailable) == "cpu"
    with pytest.raises(ValueError, match="CUDA недоступна"):
        dub_line.choose_device("cuda", unavailable)
    available = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))
    assert dub_line.choose_device("auto", available) == "cuda"
    assert dub_line.choose_device("cpu", available) == "cpu"


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
def test_ffmpeg_cuts_requested_window_and_preserves_audible_input(tmp_path):
    src = tmp_path / "input.wav"
    with wave.open(str(src), "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x10" * 48000)
    dst = tmp_path / "clip.wav"
    dub_line.decode_utterance(src, dst, start=0.5, end=2)
    with wave.open(str(dst), "rb") as audio:
        assert audio.getnframes() == 24000
        assert audio.readframes(1) == b"\x00\x10"


@pytest.mark.parametrize("failure", [None, "timeout", "nan"])
def test_score_command_preserves_wer_when_wavlm_fails(tmp_path, monkeypatch, capsys, failure):
    original = tmp_path / "source.wav"
    dubbed = tmp_path / "dubbed.wav"
    text = tmp_path / "translation.txt"
    text.write_text("Привет мир", encoding="utf-8")
    timeout = subprocess.TimeoutExpired("ffmpeg", 120) if failure == "timeout" else None
    decode = Mock(side_effect=[None, timeout])
    asr = Mock(return_value=["Привет"])
    wavlm = float("nan") if failure == "nan" else 0.75
    similarity = Mock(return_value=({"wavlm": wavlm}, {}))
    monkeypatch.setattr(dub_line, "decode_utterance", decode)
    monkeypatch.setattr(dub_line, "asr_transcripts", asr)
    monkeypatch.setattr(dub_line, "voice_scores", similarity)
    monkeypatch.setattr(dub_line, "run", Mock(side_effect=AssertionError("unexpected synthesis")))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dub_line.py",
            "score",
            str(original),
            str(dubbed),
            "--text-file",
            str(text),
            "--device",
            "cpu",
        ],
    )

    assert dub_line.main() == (2 if failure else 0)
    report = json.loads(capsys.readouterr().out)
    assert report["metrics"] == {
        "wer": 0.5,
        "cer": 4 / 10,
        "wavlm": None if failure else 0.75,
    }
    assert set(report["errors"]) == ({"wavlm"} if failure else set())
    assert asr.call_args.args[0][0][1] == "ru"
    assert [call.args[0] for call in decode.call_args_list] == [dubbed, original]
    if failure == "timeout":
        similarity.assert_not_called()
    else:
        assert similarity.call_args.kwargs == {"with_ecapa": False}
