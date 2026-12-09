"""Split the full soundtrack into aligned HTDemucs stems."""

from contextlib import ExitStack
from fractions import Fraction

import numpy as np
import soundfile as sf
import torch

from .config import CONFIG


def load_model(path, device):
    from audio_separator.separator.uvr_lib_v5.demucs.htdemucs import HTDemucs

    with torch.serialization.safe_globals([
        (HTDemucs, 'demucs.htdemucs.HTDemucs'),
        (np._core.multiarray.scalar, 'numpy.core.multiarray.scalar'),
        np.dtype, np.dtypes.Float64DType, Fraction,
    ]):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = HTDemucs(*checkpoint['args'], **checkpoint['kwargs'])
    model.load_state_dict(checkpoint['state'])
    return model.to(device).eval()


@torch.inference_mode()
def separate(audio, output, checkpoint, device):
    from audio_separator.separator.uvr_lib_v5.demucs.apply import apply_model

    settings = CONFIG['separator']
    rate = settings['sample_rate']
    step = round(settings['window_seconds'] * rate)
    context = round(settings['context_seconds'] * rate)
    model = load_model(checkpoint, device)
    with ExitStack() as stack:
        streams = {
            name: stack.enter_context(sf.SoundFile(
                output / filename, 'w', samplerate=rate, channels=settings['channels'],
                subtype=settings['wav_subtype'],
            ))
            for name, filename in settings['files'].items()
        }
        for start in range(0, len(audio), step):
            end = min(start + step, len(audio))
            left, right = max(0, start - context), min(len(audio), end + context)
            mix = torch.from_numpy(audio[left:right].T.copy())
            mono = mix.mean(0)
            mean, scale = mono.mean(), mono.std(unbiased=False)
            if scale < settings['silence_std']:
                estimates = torch.zeros((len(model.sources), *mix.shape))
                estimates[model.sources.index('other')] = mix
            else:
                estimates = apply_model(model, ((mix - mean) / scale)[None],
                                        device=device, **settings['inference'])[0].cpu()
                estimates = estimates * scale + mean
            core = estimates[..., start - left:end - left].numpy()
            stems = dict(zip(model.sources, core, strict=True))
            for name, signal in stems.items():
                streams[name].write(signal.T)
            streams['background'].write((stems['drums'] + stems['bass'] + stems['other']).T)
