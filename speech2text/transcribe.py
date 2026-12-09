"""Write aligned soundtrack stems and speech-recognition JSON files."""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from . import parakeet, separate, vad
from .config import CONFIG, MODELS


def read_audio(source, *, rate=CONFIG['audio']['speech_sample_rate'], channels=1, vocals=None):
    settings = CONFIG['audio']
    threads = str(settings['ffmpeg_threads'])
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-threads', threads, '-i', str(source)]
    if vocals is None:
        command += ['-map', '0:a:0']
    else:
        mono = f'aformat=sample_rates={rate}:channel_layouts=mono,asetpts=PTS-STARTPTS'
        mix = (
            f"[0:a:0]{mono},volume={settings['original_gain']}[original];[1:a:0]{mono}[voice];"
            '[original][voice]amix=inputs=2:duration=first:normalize=0[mix]'
        )
        command += ['-threads', threads, '-i', str(vocals), '-filter_complex_threads', threads,
                    '-filter_complex', mix, '-map', '[mix]']
    command += ['-filter_threads', threads, '-ac', str(channels), '-ar', str(rate),
                '-f', 'f32le', '-c:a', 'pcm_f32le', 'pipe:1']
    audio = np.frombuffer(subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout, dtype='<f4')
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError(f'Expected a nonempty audio track with finite samples: {source}')
    return audio.copy() if channels == 1 else audio.reshape(-1, channels)


def timestamp_spans(spans):
    rate = CONFIG['audio']['speech_sample_rate']
    return [{'start': start / rate, 'end': end / rate} for start, end in spans]


def transcribe(source, output, *, device=CONFIG['device']):
    output_settings = CONFIG['output']
    separator = CONFIG['separator']
    detector = CONFIG['vad']
    recognizer = CONFIG['parakeet']
    rate = CONFIG['audio']['speech_sample_rate']
    source = Path(source).resolve()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prefix = source.stem[:output_settings['filename_prefix_length']]
    run_name = f"{prefix}-{uuid4().hex[:output_settings['run_id_length']]}"

    original = read_audio(source)
    speech, probabilities = vad.detect_speech(original, MODELS / detector['model_dir'])
    chunks, forced = vad.cut_and_merge(speech, len(original), probabilities)
    segments = timestamp_spans(chunks)
    media = {
        'input': str(source), 'duration': len(original) / rate,
        'separator': separator['model'], 'stems': separator['files'],
    }
    del original, probabilities

    with TemporaryDirectory(dir=output, prefix='.run-') as temporary:
        staging = Path(temporary) / run_name
        staging.mkdir()
        separate.separate(read_audio(source, rate=separator['sample_rate'], channels=separator['channels']),
                          staging, MODELS / separator['checkpoint'], device)
        transcript = []
        if chunks:
            audio = read_audio(source, vocals=staging / separator['files']['vocals'])
            engine = parakeet.load_model(MODELS / recognizer['checkpoint'], device)
            transcript = [dict(segment, text=parakeet.transcribe_audio(audio[start:end], engine))
                          for segment, (start, end) in zip(segments, chunks)]
        results = {
            output_settings['vad_file']: {
                **media, 'model': detector['model'], 'model_revision': detector['revision'],
                'speech': timestamp_spans(speech), 'chunks': segments,
                'forced_cuts': [cut / rate for cut in forced],
            },
            output_settings['transcript_file']: {
                **media, 'model': recognizer['model'], 'model_revision': recognizer['revision'],
                'original_gain': CONFIG['audio']['original_gain'], 'chunks': transcript,
                'text': ' '.join(x['text'] for x in transcript if x['text']),
            },
        }
        for name, result in results.items():
            content = json.dumps(result, ensure_ascii=False, indent=output_settings['json_indent'], allow_nan=False)
            (staging / name).write_text(content + '\n', encoding='utf-8')
        return staging.rename(output / run_name)
