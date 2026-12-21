import soundfile as sf
import torch
from omnivoice import OmniVoice


class VoiceOverWorkerModelOmniVoice:
    def __init__(self):

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = OmniVoice.from_pretrained("drbaph/OmniVoice-bf16",
                                               device_map="cuda:0", dtype=torch.float16)

    def voice_over(self, path_to_reference: str, text: str, savepath: str, duration: int) -> str:

        generated_audio = self.model.generate(text=text, ref_audio=path_to_reference,
                                              duration=duration)
        sf.write(savepath, generated_audio[0], 24000)
