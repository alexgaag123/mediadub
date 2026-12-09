"""Load the settings shared by the speech pipeline."""

from pathlib import Path

import yaml

CONFIG = yaml.safe_load(Path(__file__).with_suffix('.yaml').read_text(encoding='utf-8'))
MODELS = Path(__file__).resolve().parents[1] / CONFIG['models_dir']
