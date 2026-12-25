import ctranslate2
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer


class TranslationWorkerModelNLLB200:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.compute_type = "int8" if self.device == "cuda" else "default"

        model_dir = snapshot_download(
            repo_id="KomorebiAI/nllb-200-1.3B-ct2", allow_patterns=["*.bin", "*.json", "*.txt"]
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir, src_lang="eng_Latn", fix_mistral_regex=True
        )
        self.translator = ctranslate2.Translator(
            model_dir, device=self.device, compute_type=self.compute_type
        )

    def translate(self, text: str) -> str:
        encoded_tokens = self.tokenizer(text, add_special_tokens=True)["input_ids"]
        source_tokens = self.tokenizer.convert_ids_to_tokens(encoded_tokens)

        target_prefix = ["rus_Cyrl"]

        results = self.translator.translate_batch(
            [source_tokens], target_prefix=[target_prefix], beam_size=4
        )

        result = results[0]
        hyp = result.hypotheses[0]
        target_tokens = hyp[1:] if (len(hyp) > 0 and hyp[0] == "rus_Cyrl") else hyp

        decoded = self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(target_tokens))
        assert isinstance(decoded, str)
        result = decoded.strip()
        return result
