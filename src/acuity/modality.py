"""The modality seam.

A :class:`Modality` plugs a domain (text, RNA) into the shared trunk +
optimizer + trainer. The core never imports a modality; it programs against
this interface, so adding a modality is: implement these methods in
``acuity.<name>`` and register it in :func:`get_modality`.

Two halves:

- :class:`AcuityModel`: base class every modality's model subclasses. It owns
  the optimizer-routing declaration (``optim_param_spec``) that keeps
  :func:`acuity.optimizer.create_optimizer` modality-blind, and the tag-keyed
  checkpoint API (mixed in from :mod:`acuity.checkpoint`).
- :class:`Modality`: the data / loss / eval / CLI surface the trainer drives.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Iterator

from torch import Tensor, nn

from .checkpoint import CheckpointMixin


class AcuityModel(CheckpointMixin, nn.Module):
    """Base for all modality models: ``embed → TransformerBlocks → head``.

    Subclasses MUST implement :meth:`optim_param_spec`. They get the tag-keyed
    ``save`` / ``load`` / ``latest_step`` checkpoint API from
    :class:`acuity.checkpoint.CheckpointMixin` for free.
    """

    def optim_param_spec(self, gb) -> list[dict]:
        """Return the list of optimizer parameter groups, built via the
        :class:`acuity.optimizer.GroupBuilder` ``gb``.

        Route stacked matrices to ``gb.muon(...)`` and embeddings / scalars to
        ``gb.adamw(...)``. Tag the learnable-acuity group ``"softmax_scale"`` so
        the s-LR schedule can find it. Example (text)::

            cfg = gb.cfg
            return [
                gb.adamw(self.wte.weight, cfg.embedding_lr, cfg.embedding_betas, cfg.embedding_weight_decay),
                gb.adamw(self.lm_head.weight, cfg.unembedding_lr, cfg.unembedding_betas, cfg.unembedding_weight_decay),
                gb.muon(self.blocks.attns.w_qkv, num_splits=3),
                gb.muon(self.blocks.attns.w_o),
                gb.muon(self.blocks.mlps.w_fc),
                gb.muon(self.blocks.mlps.w_proj),
            ]
        """
        raise NotImplementedError


class Modality(ABC):
    """A domain plugged into the shared training / eval machinery.

    Concrete modalities live in ``acuity.<name>.modality`` and are registered in
    :func:`get_modality`. The trainer and ``scripts/train.py`` only ever touch
    this interface.
    """

    name: str
    #: concrete AcuityModel subclass for this modality (used by eval to reload).
    model_cls: type | None = None

    # --- CLI / config ---
    def add_cli_args(self, parser) -> None:
        """Register modality-specific argparse flags. Default: none."""
        return None

    @abstractmethod
    def build_configs(self, args, hw) -> tuple[Any, "OptimizerConfig", "BudgetConfig"]:  # noqa: F821
        """Resolve ``(model_config, optimizer_config, budget_config)`` from parsed
        CLI args. ``--model`` selects the arch preset for this modality."""

    # --- model ---
    @abstractmethod
    def build_model(self, model_config) -> AcuityModel:
        """Construct the model (uninitialised on meta or initialised on device,
        per the trainer's convention)."""

    # --- data ---
    @abstractmethod
    def build_dataloaders(self, model_config, budget, hw) -> tuple[Iterator, Any]:
        """Return ``(train_iter, make_val_iter)``. Each iterator yields
        ``(inputs, targets, state_dict)`` already on ``hw.device``;
        ``make_val_iter`` is a zero-arg callable returning a fresh one."""

    # --- loss / eval ---
    @abstractmethod
    def loss(self, logits: Tensor, targets: Tensor) -> Tensor:
        """Training loss (causal next-token cross-entropy)."""

    @abstractmethod
    def evaluate(self, model: AcuityModel, hw, make_val_loader, eval_steps: int) -> dict[str, float]:
        """Run the modality's eval suite (held-out loss, bits per byte / per
        symbol, perplexity) and return a flat metric dict."""

    #: (metric_name, "min"|"max") the trainer tracks as the headline number.
    primary_metric: tuple[str, str] = ("loss", "min")

    def tokens_per_step(self, budget) -> int:
        """Tokens consumed per optimizer step (for tok/s + MFU reporting)."""
        return int(getattr(budget, "num_scaling_tokens_per_step", 0) or 0)


# Registry. Imported lazily so a missing optional dependency in one modality
# doesn't break importing another.
def get_modality(name: str) -> Modality:
    if name == "text":
        from .text.modality import TextModality
        return TextModality()
    if name == "bio":
        from .bio.modality import BioModality
        return BioModality()
    raise ValueError(f"unknown modality {name!r}; expected one of {', '.join(MODALITIES)}")


MODALITIES = ("text", "bio")
