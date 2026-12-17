"""CPU checks for ``scripts/core_eval.py`` on a synthetic two-task bundle.

  1. ``evaluate_checkpoint`` scores every item of every task on a tiny model,
     keeps one bit per item, and CORE is the mean chance-centred accuracy;
  2. ``--max-per-task`` caps the items scored;
  3. ``paired_bootstrap`` is zero for identical records, positive otherwise,
     and fixed by its seed; ``compare`` reads a difference at two bars.

Uses a stub byte-level tokenizer, so no tokenizer file or download is needed.

Run::

    uv run python tests/test_core_eval.py
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile

import torch

from acuity.text.config import GPTConfig
from acuity.text.model import GPT

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("core_eval", os.path.join(_HERE, "..", "scripts", "core_eval.py"))
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)


class ByteTokenizer:
    """One token per UTF-8 byte (ids 1..256), BOS = 0."""

    def get_bos_token_id(self):
        return 0

    def __call__(self, texts, prepend=None):
        return [([prepend] if prepend is not None else []) + [b + 1 for b in t.encode("utf-8")] for t in texts]


def _model():
    torch.manual_seed(0)
    m = GPT(GPTConfig(vocab_size=512, seq_len=128, num_layers=2, dim_embd=64, dim_head=16, softmax_scale=16.0))
    m.init_weights()
    torch.nn.init.normal_(m.lm_head.weight, std=0.05)
    return m


def _bundle(d):
    os.makedirs(os.path.join(d, "eval_data"))
    with open(os.path.join(d, "core.yaml"), "w") as f:
        f.write("icl_tasks:\n"
                "- label: tiny_mc\n  dataset_uri: mc.jsonl\n  icl_task_type: multiple_choice\n  num_fewshot: [1]\n"
                "- label: tiny_lm\n  dataset_uri: lm.jsonl\n  icl_task_type: language_modeling\n  num_fewshot: [0]\n")
    with open(os.path.join(d, "eval_meta_data.csv"), "w") as f:
        f.write("Eval Task,Random baseline\ntiny_mc,50\ntiny_lm,0\n")
    words = ["red", "blue", "green", "gray", "pink", "gold"]
    with open(os.path.join(d, "eval_data", "mc.jsonl"), "w") as f:
        for i, w in enumerate(words):
            f.write(json.dumps({"query": f"Color {i} is", "choices": [w, words[i - 1]], "gold": 0}) + "\n")
    with open(os.path.join(d, "eval_data", "lm.jsonl"), "w") as f:
        for w in words:
            f.write(json.dumps({"context": "The word is", "continuation": w}) + "\n")


def test_evaluate_checkpoint():
    with tempfile.TemporaryDirectory() as d:
        _bundle(d)
        m, tok = _model(), ByteTokenizer()
        rec = C.evaluate_checkpoint(m, tok, d, "cpu", log=lambda s: None)
        assert set(rec["tasks"]) == {"tiny_mc", "tiny_lm"}, rec["tasks"].keys()
        for t in rec["tasks"].values():
            assert t["n"] == 6 and len(t["correct"]) == 6 and set(t["correct"]) <= {"0", "1"}
            assert abs(t["acc"] - t["correct"].count("1") / 6) < 1e-12
        want = (rec["tasks"]["tiny_mc"]["acc"] - 0.5) / 0.5 + rec["tasks"]["tiny_lm"]["acc"]
        assert abs(rec["core"] - want / 2) < 1e-12, (rec["core"], want / 2)
        again = C.evaluate_checkpoint(m, tok, d, "cpu", log=lambda s: None)
        assert again["tasks"] == rec["tasks"], "scoring is deterministic"
        capped = C.evaluate_checkpoint(m, tok, d, "cpu", max_per_task=2, log=lambda s: None)
        assert all(t["n"] == 2 for t in capped["tasks"].values()) and capped["max_per_task"] == 2


def _rec(bits_mc, bits_lm):
    def task(bits, base):
        acc = bits.count("1") / len(bits)
        return {"n": len(bits), "acc": acc, "random_baseline": base,
                "centered": (acc - 0.01 * base) / (1 - 0.01 * base), "correct": bits}
    return {"tasks": {"mc": task(bits_mc, 25.0), "lm": task(bits_lm, 0.0)}}


def test_compare():
    a = _rec("1101101011" * 20, "0110100101" * 20)
    b = _rec("1001100011" * 20, "0110000101" * 20)
    assert C.paired_bootstrap(a, a) == 0.0
    se = C.paired_bootstrap(a, b)
    assert se > 0 and se == C.paired_bootstrap(a, b), "fixed by its seed"
    out = C.compare(a, b, seed_sd=0.0)
    assert abs(out["delta"] - (C.core_of(a) - C.core_of(b))) < 1e-12 and out["delta"] > 0
    assert out["bar"] == se and out["reading"] == ("A higher" if out["delta"] >= 2 * se else "tie")
    assert C.compare(a, b, seed_sd=1.0)["reading"] == "tie"
    assert "bar" not in C.compare(a, b)


def main() -> int:
    tests = [test_evaluate_checkpoint, test_compare]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} CORE script CPU checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
