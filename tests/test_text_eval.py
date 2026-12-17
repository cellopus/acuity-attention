"""CPU checks for the text evaluation helpers (``acuity.text.eval``).

  1. ``evaluate_loss_metrics``: loss, perplexity and bits per byte agree with a
     direct computation, and zero-byte tokens (BOS) are excluded from all three;
  2. the CORE helpers: multiple-choice prompt rendering and batching (common
     prefix), per-example scoring on a tiny model, and the chance-centred
     accuracy. Uses a stub byte-level tokenizer, so no tokenizer file is needed.

Run::

    uv run python tests/test_text_eval.py
"""

from __future__ import annotations

import math
import sys

import torch
import torch.nn.functional as F

from acuity.text.config import GPTConfig
from acuity.text.eval import (batch_sequences_mc, centered_accuracy, evaluate_example,
                              evaluate_loss_metrics, render_prompts_mc)
from acuity.text.model import GPT


class ByteTokenizer:
    """One token per UTF-8 byte (ids 1..256), BOS = 0."""

    def get_bos_token_id(self):
        return 0

    def __call__(self, texts, prepend=None):
        out = []
        for t in texts:
            ids = [b + 1 for b in t.encode("utf-8")]
            out.append(([prepend] if prepend is not None else []) + ids)
        return out


def _model():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=512, seq_len=64, num_layers=2, dim_embd=64, dim_head=16, softmax_scale=16.0))
    m.init_weights()
    torch.nn.init.normal_(m.lm_head.weight, std=0.05)
    m.eval()
    return m


def test_loss_metrics():
    m = _model()
    torch.manual_seed(1)
    x = torch.randint(0, 512, (2, 64))
    y = torch.randint(1, 512, (2, 64))
    y[0, :5] = 0                                        # BOS targets: zero bytes, excluded
    token_bytes = torch.full((512,), 2, dtype=torch.int64)
    token_bytes[0] = 0
    out = evaluate_loss_metrics(m, [(x, y, {})], 1, token_bytes)
    with torch.no_grad():
        nll = F.cross_entropy(m(x).view(-1, 512), y.view(-1), reduction="none")
    keep = y.view(-1) != 0
    loss = float(nll[keep].mean())
    assert abs(out["loss"] - loss) < 1e-4, (out["loss"], loss)
    assert abs(out["ppl"] - math.exp(loss)) < 1e-3 * math.exp(loss)
    assert abs(out["bpb"] - loss / (2 * math.log(2))) < 1e-4, out


def test_core_helpers():
    tok = ByteTokenizer()
    item = {"query": "The sky is", "choices": ["blue", "green"], "gold": 0}
    prompts = render_prompts_mc(item, " ")
    assert prompts == ["The sky is blue", "The sky is green"], prompts
    tokens, starts, ends = batch_sequences_mc(tok, prompts)
    assert starts == [len("The sky is ") + 1] * 2, starts       # +1 for BOS
    assert ends == [len(t) for t in tokens]
    m = _model()
    data = [item, {"query": "Grass is", "choices": ["green", "blue"], "gold": 0}]
    meta = {"task_type": "multiple_choice", "num_fewshot": 1, "continuation_delimiter": " "}
    r = evaluate_example(0, m, tok, data, "cpu", meta)
    assert isinstance(r, bool)
    assert abs(centered_accuracy(0.625, 25.0) - 0.5) < 1e-12
    assert centered_accuracy(0.25, 25.0) == 0.0


def main() -> int:
    tests = [test_loss_metrics, test_core_helpers]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} text eval CPU checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
