"""NeMo greedy decoding for NVIDIA Parakeet TDT 0.6B v3."""

import torch

from .config import CONFIG


def load_model(path, device):
    from nemo.collections.asr.models import EncDecRNNTBPEModel
    from omegaconf import OmegaConf

    model = EncDecRNNTBPEModel.restore_from(str(path), map_location='cpu').to(device).eval()
    decoding = OmegaConf.merge(OmegaConf.to_container(model.cfg.decoding, resolve=True),
                               CONFIG['parakeet']['decoding'])
    model.change_decoding_strategy(decoding, verbose=False)
    return model


@torch.inference_mode()
def transcribe_audio(audio, model):
    hypothesis, = model.transcribe([audio], return_hypotheses=True, **CONFIG['parakeet']['inference'])
    return hypothesis.text.strip()
