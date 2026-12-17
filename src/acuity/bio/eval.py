"""Evaluation for the biosequence LM: mean next-token cross-entropy (``loss``,
nats), perplexity (``ppl``), **bits per token** (``bpt``) and **bits per
symbol** (``bpb`` — total nats over the symbols the targets cover, so it is
the per-base analogue of text's bits per byte and the metric
used to compare scales at every ``kmer``; at k = 1 it equals ``bpt``). ``token_bases``
maps each token id to the number of symbols it covers (``KmerLayout.token_bases``);
the delimiter counts as one symbol. DDP-aware."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F


@torch.no_grad()
def evaluate_bio_loss_metrics(model, batches, steps, token_bases=None) -> dict:
    device = next(model.parameters()).device
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=device)
    total_tokens = torch.tensor(0, dtype=torch.int64, device=device)
    total_bases = torch.tensor(0, dtype=torch.int64, device=device)
    tb = None if token_bases is None else torch.as_tensor(token_bases, dtype=torch.int64, device=device)
    it = iter(batches)
    for _ in range(steps):
        try:
            x, y, *_ = next(it)
        except StopIteration:
            break
        logits = model(x.long())
        B, T, V = logits.shape
        total_nats += F.cross_entropy(logits.view(B * T, V), y.view(B * T), reduction="sum", ignore_index=-1)
        valid = y.view(-1) >= 0
        total_tokens += valid.sum()
        total_bases += (tb[y.view(-1).clamp_min(0)] * valid).sum() if tb is not None else valid.sum()
    if dist.is_initialized():
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tokens, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bases, op=dist.ReduceOp.SUM)
    n, nb = total_tokens.item(), total_bases.item()
    if n == 0:
        return {"loss": float("inf"), "ppl": float("inf"), "bpt": float("inf"), "bpb": float("inf")}
    loss = total_nats.item() / n
    return {"loss": loss, "ppl": math.exp(loss), "bpt": loss / math.log(2),
            "bpb": total_nats.item() / nb / math.log(2), "bases_per_token": nb / n}
