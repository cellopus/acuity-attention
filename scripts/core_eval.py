"""CORE on a text checkpoint, and the comparison of two CORE records.

CORE (Li et al., 2024, DataComp-LM, https://arxiv.org/abs/2406.11794) averages
22 zero- and few-shot tasks, each task's accuracy centred on its random
baseline so that chance is 0 and a perfect score is 1. Every item of every task
is scored, so a record is deterministic for a given checkpoint.

    uv run python -m scripts.core_eval --model-tag text-d8-h128-s16 --out runs/core-text-d8-h128-s16.json

``--compare A.json B.json`` reads two records of models scored on the same
items: the difference CORE(A) − CORE(B) and its evaluation standard error from a
paired bootstrap over items (resampled within each task, the same draw for both
models). ``--seed-sd`` adds the training-seed term, the standard deviation of
CORE across training seeds measured separately, and reports the bar
``sqrt(se² + 2·sd²)`` and the difference read at two bars:

    uv run python -m scripts.core_eval --compare runs/core-a.json runs/core-b.json --seed-sd 0.0079

The eval bundle (``core.yaml``, ``eval_meta_data.csv``, ``eval_data/``) is the
packaging of the DCLM tasks used by nanochat:

    curl -LO https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip
    unzip eval_bundle.zip -d ~/.cache/acuity       # → ~/.cache/acuity/eval_bundle

Its location is ``--bundle``, else ``$ACUITY_TEXT_EVAL_DIR``, else
``~/.cache/acuity/eval_bundle``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 0
BAR_K = 2.0          # a difference beyond BAR_K bars is read as a win for one side


def evaluate_checkpoint(model, tokenizer, bundle: str, device, max_per_task: int | None = None,
                        log=print) -> dict:
    """Score every CORE task of ``bundle``; keep one correct/incorrect bit per item."""
    import torch

    from acuity.text.eval import (centered_accuracy, evaluate_task_examples,
                                  load_core_data, load_core_tasks)

    tasks = load_core_tasks(bundle)
    rec = {"max_per_task": max_per_task, "tasks": {}}
    model.eval()
    with torch.no_grad():
        for task in tasks:
            data = load_core_data(bundle, task)
            meta = {k: task[k] for k in ("task_type", "num_fewshot", "continuation_delimiter")}
            correct = evaluate_task_examples(model, tokenizer, data, device, meta, max_n=max_per_task)
            acc = sum(correct) / len(correct)
            rec["tasks"][task["label"]] = {
                "n": len(correct), "acc": acc, "random_baseline": task["random_baseline"],
                "centered": centered_accuracy(acc, task["random_baseline"]),
                "correct": "".join("1" if c else "0" for c in correct),
            }
            log(f"[core] {task['label']:34s} n={len(correct):6d} acc={acc:.4f}")
    rec["core"] = core_of(rec)
    return rec


def core_of(rec: dict) -> float:
    """CORE: the mean over tasks of the chance-centred accuracy."""
    return sum(t["centered"] for t in rec["tasks"].values()) / len(rec["tasks"])


def paired_bootstrap(rec_a: dict, rec_b: dict, B: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED) -> float:
    """Standard error of CORE(a) − CORE(b): items resampled within each task,
    the same resample for both models (both scored the same items)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    labels = sorted(rec_a["tasks"])
    assert labels == sorted(rec_b["tasks"]), "the two records scored different task sets"
    diff = np.zeros(B)
    for lab in labels:
        ta, tb = rec_a["tasks"][lab], rec_b["tasks"][lab]
        a = np.frombuffer(ta["correct"].encode(), dtype=np.uint8) - ord("0")
        b = np.frombuffer(tb["correct"].encode(), dtype=np.uint8) - ord("0")
        assert len(a) == len(b), f"{lab}: different item counts"
        idx = rng.integers(0, len(a), size=(B, len(a)), dtype=np.int32)
        base = 0.01 * ta["random_baseline"]
        da = (a[idx].mean(axis=1) - base) / (1 - base)
        db = (b[idx].mean(axis=1) - base) / (1 - base)
        diff += da - db
    diff /= len(labels)
    return float(diff.std(ddof=1))


def compare(rec_a: dict, rec_b: dict, seed_sd: float | None = None) -> dict:
    delta = core_of(rec_a) - core_of(rec_b)
    se = paired_bootstrap(rec_a, rec_b)
    out = {"core_a": core_of(rec_a), "core_b": core_of(rec_b), "delta": delta, "se_eval": se}
    if seed_sd is not None:
        bar = math.sqrt(se ** 2 + 2 * seed_sd ** 2)
        out.update(seed_sd=seed_sd, bar=bar,
                   reading="A higher" if delta >= BAR_K * bar else "B higher" if delta <= -BAR_K * bar else "tie")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description="CORE on a text checkpoint, or the comparison of two CORE records")
    p.add_argument("--model-tag", default=None, help="checkpoint tag under $ACUITY_MODEL_DIR/base_checkpoints/")
    p.add_argument("--step", type=int, default=None, help="checkpoint step (default: the latest)")
    p.add_argument("--bundle", default=None, help="CORE eval bundle (default: $ACUITY_TEXT_EVAL_DIR)")
    p.add_argument("--out", default=None, help="write the record (each task's accuracy and per-item bits) here")
    p.add_argument("--max-per-task", type=int, default=None,
                   help="score only the first N items of each task (a quick check; not comparable to full runs)")
    p.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    p.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"), default=None,
                   help="compare two records instead of evaluating")
    p.add_argument("--seed-sd", type=float, default=None,
                   help="with --compare: the across-seed standard deviation of CORE, for the bar")
    args = p.parse_args()

    if args.compare:
        recs = []
        for path in args.compare:
            with open(path, encoding="utf-8") as f:
                recs.append(json.load(f))
        if any(r.get("max_per_task") is not None for r in recs):
            print("warning: a record was capped with --max-per-task", file=sys.stderr)
        print(json.dumps(compare(*recs, seed_sd=args.seed_sd), indent=2))
        return 0
    if args.model_tag is None:
        p.error("--model-tag is required (or --compare A.json B.json)")

    import torch

    from acuity.text.config import EVAL_DIR, TokenizerConfig
    from acuity.text.model import GPT
    from acuity.text.tokenizer import RustBPETokenizer

    bundle = args.bundle or EVAL_DIR
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    t0 = time.time()
    model, _, meta = GPT.load(args.model_tag, args.step, device)
    tok = RustBPETokenizer.from_directory(TokenizerConfig(vocab_size=model.config.vocab_size))
    assert tok.get_vocab_size() == model.config.vocab_size, "tokenizer and checkpoint vocabularies differ"
    rec = evaluate_checkpoint(model, tok, bundle, device, args.max_per_task,
                              log=lambda s: print(s, flush=True))
    rec = {"model_tag": args.model_tag, "step": meta.get("step"),
           "softmax_scale": model.config.softmax_scale, "dim_head": model.config.dim_head,
           "num_layers": model.config.num_layers, "bundle": bundle,
           "minutes": round((time.time() - t0) / 60, 2), **rec}
    print(f"[core] {args.model_tag}: CORE = {rec['core']:.4f} ({rec['minutes']} min)")
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rec, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
