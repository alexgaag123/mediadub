"""FireRedVAD speech detection and non-overlapping ASR chunks."""

import sys

import numpy as np

from .config import CONFIG


def detect_speech(audio, model_dir):
    rate = CONFIG['audio']['speech_sample_rate']
    settings = CONFIG['vad']
    if len(audio) < round(settings['frame_length_ms'] * rate / 1000):
        return [], np.empty(0)
    import torch
    from fireredvad import FireRedVad, FireRedVadConfig

    # Cut & Merge below handles long speech, including the cut's placement.
    config = FireRedVadConfig(max_speech_frame=sys.maxsize, **settings['detector'])
    vad = FireRedVad.from_pretrained(str(model_dir), config)
    pcm = np.clip(np.rint(audio * 32768), -32768, 32767).astype('<i2')
    with torch.inference_mode():
        _, raw = vad.detect((pcm, rate), do_postprocess=False)
    probabilities = raw.numpy().reshape(-1)
    decisions = vad.vad_postprocessor.process(probabilities.tolist())
    samples = len(audio)
    timestamps = vad.vad_postprocessor.decision_to_segment(decisions, samples / rate)
    return [(round(start * rate), min(samples, round(end * rate)))
            for start, end in timestamps], probabilities


def cut_and_merge(speech, samples, probabilities):
    rate = CONFIG['audio']['speech_sample_rate']
    settings = CONFIG['vad']
    frame_shift = round(settings['frame_shift_ms'] * rate / 1000)
    padding = round(settings['padding_ms'] * rate / 1000)
    target = round(settings['target_chunk_seconds'] * rate)
    maximum = round(settings['max_chunk_seconds'] * rate)
    minimum_cut = round(settings['min_forced_cut_seconds'] * rate)

    units = []
    for start, end in speech:
        if units and start - units[-1][1] <= 2 * padding:
            units[-1] = (units[-1][0], end)
        else:
            units.append((start, end))

    pieces, forced = [], []
    for start, end in units:
        while end - start > maximum - 2 * padding:
            first = (start + minimum_cut + frame_shift - 1) // frame_shift
            last = (start + maximum - 2 * padding) // frame_shift + 1
            scores = probabilities[first:last]
            candidates = (first + np.flatnonzero(scores == scores.min())) * frame_shift
            cut = int(candidates[np.argmin(abs(candidates - start - target))])
            pieces.append((start, cut))
            forced.append(cut)
            start = cut
        pieces.append((start, end))

    chunks = []
    for index, (start, end) in enumerate(pieces):
        left, right = max(0, start - padding), min(samples, end + padding)
        if index:
            left = max(left, (pieces[index - 1][1] + start) // 2)
        if index + 1 < len(pieces):
            right = min(right, (end + pieces[index + 1][0]) // 2)
        if chunks and chunks[-1][1] - chunks[-1][0] < target and right - chunks[-1][0] <= maximum:
            chunks[-1] = (chunks[-1][0], right)
        else:
            chunks.append((left, right))
    return chunks, forced
