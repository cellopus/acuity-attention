"""Tag-keyed checkpoint I/O, shared across modalities.

Layout under ``$ACUITY_MODEL_DIR/base_checkpoints/<tag>/``:

    step_{N:06d}.pt              {"model": weights}             written by rank 0
    step_{N:06d}.json            the run meta, with ``model_config``  rank 0
    optim_{N:06d}_rank{R}.pt     rank R's optimizer state            every rank

The weights are replicated across ranks, so one copy is written. The optimizer
state is not: the distributed optimizer shards it (each rank holds the Muon
buffers of the matrices it updates and its slice of the large AdamW moments),
so every rank writes its own file. Each file is
written to a temporary name and renamed into place, so a reader never sees a
partial file. ``model_config`` is filled in from ``self.config``, so ``load``
rebuilds the model without the caller passing the config. Checkpoints written in
the older single-file form (``{"model", "optimizer"}`` in ``step_N.pt``) still load.

Mixed into :class:`acuity.modality.AcuityModel`. A subclass sets the class
attribute ``config_cls`` (its config dataclass) and may override
``post_load_reset`` to restore non-persistent buffers (e.g. RoPE cos/sin) after
the meta → ``to_empty`` → ``load_state_dict`` flow.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, fields

import torch

from .config import MODEL_DIR


def _atomic_torch_save(obj, path: str) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_write_text(text: str, path: str) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


class CheckpointMixin:
    config_cls: type     # set by each model subclass

    def post_load_reset(self) -> None:
        """Hook: restore non-persistent buffers after load. Default no-op."""
        return None

    @staticmethod
    def checkpoint_dir(tag: str) -> str:
        return os.path.join(MODEL_DIR, "base_checkpoints", tag)

    @staticmethod
    def _ckpt_paths(ckpt_dir: str, step: int) -> tuple[str, str]:
        stem = f"step_{step:06d}"
        return os.path.join(ckpt_dir, f"{stem}.pt"), os.path.join(ckpt_dir, f"{stem}.json")

    @staticmethod
    def _optim_path(ckpt_dir: str, step: int, rank: int) -> str:
        return os.path.join(ckpt_dir, f"optim_{step:06d}_rank{rank}.pt")

    def save(self, tag: str, step: int, optimizer_state: dict | None, meta: dict, rank: int = 0) -> None:
        """Write this rank's part of a checkpoint under ``checkpoint_dir(tag)``:
        the weights and the meta on rank 0, the optimizer state on every rank.
        Every rank calls it at the same step."""
        ckpt_dir = self.checkpoint_dir(tag)
        os.makedirs(ckpt_dir, exist_ok=True)
        pt_path, json_path = self._ckpt_paths(ckpt_dir, step)
        if rank == 0:
            _atomic_torch_save({"model": self.state_dict()}, pt_path)
            meta = {"model_config": asdict(self.config), **meta}
            _atomic_write_text(json.dumps(meta, indent=2, default=str), json_path)
        if optimizer_state is not None:
            _atomic_torch_save(optimizer_state, self._optim_path(ckpt_dir, step, rank))

    @classmethod
    def load(cls, tag: str, step: int | None, device: torch.device | str,
             rank: int = 0) -> tuple["CheckpointMixin", dict | None, dict]:
        """Rebuild a model from a checkpoint tag → ``(model, optimizer_state, meta)``.

        ``step=None`` picks the latest. The model is placed on ``device`` in
        bf16, except parameters saved in fp32 (the trainer holds the learnable
        scale's θ and the q/k gains in fp32), which keep their saved values.
        ``optimizer_state`` is ``rank``'s (``None`` if it was not saved).
        Unknown ``model_config`` fields are ignored.
        """
        ckpt_dir = cls.checkpoint_dir(tag)
        if step is None:
            step = cls.latest_step(tag)
            assert step is not None, f"No checkpoints found for tag {tag!r} under {ckpt_dir}"
        pt_path, json_path = cls._ckpt_paths(ckpt_dir, step)
        blob = torch.load(pt_path, map_location=device, weights_only=False)
        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        optim_path = cls._optim_path(ckpt_dir, step, rank)
        if os.path.exists(optim_path):
            optimizer_state = torch.load(optim_path, map_location=device, weights_only=False)
        else:
            optimizer_state = blob.get("optimizer")          # the older single-file form
        valid_cfg = {fld.name for fld in fields(cls.config_cls)}
        raw_cfg = {k: v for k, v in meta["model_config"].items() if k in valid_cfg}
        config = cls.config_cls(**raw_cfg)
        with torch.device("meta"):
            model = cls(config)
        model.to_empty(device=device)
        model.load_state_dict(blob["model"], assign=True)
        model.post_load_reset()
        model.to(torch.bfloat16)
        for name, prm in model.named_parameters():      # restore what the trainer held in fp32
            saved = blob["model"].get(name)
            if saved is not None and saved.dtype == torch.float32:
                prm.data = saved.to(device=prm.device)
        return model, optimizer_state, meta

    @classmethod
    def latest_step(cls, tag: str) -> int | None:
        ckpt_dir = cls.checkpoint_dir(tag)
        if not os.path.isdir(ckpt_dir):
            return None
        steps: list[int] = []
        for name in os.listdir(ckpt_dir):
            if name.startswith("step_") and name.endswith(".pt"):
                try:
                    steps.append(int(name[len("step_"):-len(".pt")]))
                except ValueError:
                    pass
        return max(steps) if steps else None
