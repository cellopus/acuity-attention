"""Text (causal-LM) modality — the GPT test vehicle for Acuity Attention."""

from .config import GPT_PRESETS, GPTConfig, TokenizerConfig, gpt_config_preset
from .model import GPT

__all__ = ["GPT", "GPTConfig", "TokenizerConfig", "GPT_PRESETS", "gpt_config_preset"]
