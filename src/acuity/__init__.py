"""Acuity Attention: attention with unit-normalized queries and keys and an
explicit softmax scale ``s`` decoupled from the head dimension.

Only the cheap, modality-agnostic surface is re-exported here. Models and
modalities live in submodules; import them directly:

    from acuity.attention import acuity_attention
    from acuity.optimizer import create_optimizer
    from acuity.modality import get_modality
    from acuity.text.model import GPT
    from acuity.bio.model import BioLM
"""

from .attention import (
    ACUITY_DEFAULT_SCALE,
    NormFactory,
    acuity_attention,
    l2norm,
    rmsnorm,
)
from .config import MODEL_DIR, BudgetConfig, OptimizerConfig
from .runtime import DummyWandb, HardwareConfig

__version__ = "0.1.0"

__all__ = [
    "acuity_attention",
    "l2norm",
    "rmsnorm",
    "NormFactory",
    "ACUITY_DEFAULT_SCALE",
    "OptimizerConfig",
    "BudgetConfig",
    "MODEL_DIR",
    "HardwareConfig",
    "DummyWandb",
    "__version__",
]
