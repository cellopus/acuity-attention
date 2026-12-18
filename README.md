# Acuity Attention

Code for **Attention Regulates Resolution, Not Sharpness: A Diffraction Limit for the Softmax Scale**
([arXiv:2612.29209](https://arxiv.org/abs/2612.29209), 2026), by Meiying Xue, Yu Wang
and Bing Zhou.

Attention whose queries and keys are normalized to unit length before the dot
product, so every logit is a cosine in [-1, 1], multiplied by an explicit
softmax scale `s` (the "acuity") that is independent of the head dimension `D`:

    softmax(s · q̂ · k̂ᵀ) v,    q̂ = q/‖q‖,  k̂ = k/‖k‖

Setting `s = sqrt(D)` reproduces the canonical `1/sqrt(D)` scaling on
RMS-normalized queries and keys without gains, so the usual recipe is the special
case `s = sqrt(D)`. The recommended setting is a fixed `s = 16`.

The code trains small decoder-only transformers (ReLU² MLP, RoPE, Muon + AdamW)
with this attention on two modalities: text (ClimbMix, BPE tokens) and RNA
(Ensembl cDNA, single nucleotides or fixed-frame k-mers). The attention layer is
the only variable; `src/acuity/attention.py` holds it.

## Install

    uv sync

Python 3.14 and CUDA GPUs for training (`torchrun` for several GPUs on one
node). The tests and the numerical checks run on CPU.

## Data

Every location comes from an environment variable:

| variable | holds | default |
|---|---|---|
| `ACUITY_TEXT_DATA_DIR` | ClimbMix parquet shards (`text` column; the last shard is the validation split) | `~/.cache/acuity/climbmix` |
| `ACUITY_TEXT_TOKEN_DIR` | the trained tokenizer | `~/.cache/acuity/tokenizer` |
| `ACUITY_BIO_DATA_DIR` | the prepared RNA dataset | `~/.cache/acuity/bio` |
| `ACUITY_MODEL_DIR` | checkpoints (`base_checkpoints/<tag>/`) | `~/.cache/acuity/models` |
| `ACUITY_TEXT_EVAL_DIR` | the CORE eval bundle (`core.yaml`, `eval_meta_data.csv`, `eval_data/`) | `~/.cache/acuity/eval_bundle` |

Text: the ClimbMix shards as nanochat publishes them on Hugging Face
(`karpathy/climbmix-400b-shuffle`). The loader trains on every shard in the
directory but the last and validates on the last, so fetch training shards from
`shard_00000.parquet` up, plus the validation shard `shard_06542.parquet`. A
shard holds about 54M tokens; the 8-layer model trains on about 1B, so about 25
shards (packing drops some of each shard), and larger models need more:

    mkdir -p ~/.cache/acuity/climbmix && cd ~/.cache/acuity/climbmix
    for i in $(seq -f %05g 0 24) 06542; do
      curl -sLO https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main/shard_$i.parquet
    done

Then train the 32K BPE tokenizer on the shards (writes the tokenizer and the
per-token byte counts used for bits per byte):

    uv run python -m scripts.tok_train
    uv run python -m scripts.tok_eval        # optional: compression vs GPT-2 / GPT-4

RNA: build the dataset from Ensembl cDNA FASTA files laid out as
`<root>/{Animal16,Plant16}/<species>/cdna.fa.bgz` (with `.fai` indexes; 16
animal and 16 plant species, listed with their genome assemblies in the paper's
appendix), then check it:

    uv run python scripts/bio_prepare.py --root /path/to/ensembl --modality cdna --workers 16
    uv run python scripts/bio_prepare.py --root /path/to/ensembl --modality cdna --validate

## Train

Text, 8 layers, head dimension 128, fixed scale 16 (`--run dummy` turns off
wandb; `--model-tag` names the checkpoint):

    uv run python -m scripts.train --modality text --model d8 --dim-head 128 \
        --softmax-scale 16 --run dummy --model-tag text-d8-h128-s16 --device-batch-size 32

RNA, 12 layers, 5-mer tokens, head dimension 128, fixed scale 16:

    uv run python -m scripts.train --modality bio --model d12 --kmer 5 --dim-head 128 \
        --softmax-scale 16 --run dummy --model-tag rna-d12-k5-h128-s16 --device-batch-size 32

Without `--softmax-scale` the scale is `sqrt(D)`. Other options:
`--learnable-scale {global,per_layer,per_head}` (initialised at
`--softmax-scale`), `--seq-len`, `--num-iterations` to fix the step count (the
horizon otherwise follows 12 tokens per parameter), and the recipe knobs
`--lr-mult`, `--param-dtype fp32` and `--adamw-decay-mult`. Text only:
`--s-optim decoupled` (the learnable scale on its own Adam and schedule),
`--qk-gain` (learnable per-channel query/key gains), and `--min-doc-tokens N`
(each row is the start of one document of at least `N` tokens instead of packed
documents; used for contexts up to 65,536). `--help` lists everything.

Checkpoints go to `$ACUITY_MODEL_DIR/base_checkpoints/<tag>/`: the weights
(`step_N.pt`) and the run's configuration (`step_N.json`) once, and the
optimizer state as one file per GPU (`optim_N_rankR.pt`), since the distributed
optimizer shards it.

To sweep the scale, loop over the √2 grid:

    for s in 5.66 8 11.31 16 22.63 32 45.25; do
      uv run python -m scripts.train --modality text --model d8 --dim-head 128 \
          --softmax-scale $s --run dummy --model-tag text-d8-h128-s$s --device-batch-size 32
    done

## Evaluate

Held-out loss (text: bits per byte; RNA: bits per symbol) and, with `--probe`,
the attention margin of every layer and head and the resolution
`rho = mean over layers and heads of s · Δ_QK / ln(T − 1)`, where `Δ_QK` is the
top cosine of each query minus the mean cosine of its other visible keys:

    uv run python -m scripts.eval --modality text --model d8 --model-tag text-d8-h128-s16 \
        --probe --per-layer --device-batch-size 4 --probe-batches 16 --probe-out runs/text-d8-h128-s16.json

For RNA add the training's data flags (`--modality bio --kmer 5`). The JSON
holds `metrics` (`loss`, `bpb`, …) and `probe` (`rho`, `rho_layers`, and per
layer and head: `scale`, `delta`, `soft_delta`, `top1_mass`, `entropy`, …).
`--geometry-null` adds the shuffled-key null `delta_perm`.

`--softmax-scale s` evaluates a fixed-scale checkpoint at the scale `s` with its
weights frozen; the JSON then records `softmax_scale` (evaluated) and
`softmax_scale_trained`. Sweeping it traces a frozen model's loss against the
scale; its minimum sits at the scale the model was trained at:

    for s in 8 11.31 16 22.63 32; do
      uv run python -m scripts.eval --modality text --model d8 --model-tag text-d8-h128-s16 \
          --softmax-scale $s --device-batch-size 4 --probe-out runs/text-d8-h128-s16-at-$s.json
    done

## CORE

The downstream check of the paper's appendix: CORE (the 22 DCLM tasks, each
task's accuracy centred on its random baseline, every item scored) on a text
checkpoint, and the difference between two checkpoints with its standard error
from a paired bootstrap over items. The tasks come from the eval bundle that
nanochat packages:

    curl -LO https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip
    unzip eval_bundle.zip -d ~/.cache/acuity      # → ~/.cache/acuity/eval_bundle
    uv run python -m scripts.core_eval --model-tag text-d8-h128-s16 --out runs/core-s16.json
    uv run python -m scripts.core_eval --model-tag text-d8-h128-s11.31 --out runs/core-s11.31.json
    uv run python -m scripts.core_eval --compare runs/core-s16.json runs/core-s11.31.json --seed-sd 0.0079

`--seed-sd` is the standard deviation of CORE across training seeds, measured
on separate runs (0.0079 in the paper); with it the comparison reports the bar
`sqrt(se² + 2·sd²)` and reads the difference at two bars.

## Proofs

    cd formal && lake exe cache get && lake build

Lean 4 with Mathlib; no `sorry`, no `axiom`. One topic per file:

- `BaselineEquiv.lean`: RMS-normalized q·k at `1/sqrt(D)` equals unit-normalized q·k at `s = sqrt(D)`.
- `Rayleigh.lean`: a key at cosine gap `Δ` over `B` distractors holds mass ≥ 1 − ε iff `s ≥ (ln B + ln((1−ε)/ε))/Δ`; half mass at `s = ln B / Δ`.
- `Compromise.lean`: one shared scale against per-layer or per-head quadratic losses is optimal at their curvature-weighted mean, and per-unit freedom gains exactly the weighted spread of the local optima.
- `Focus.lean`: the effective number of attended keys `exp(H)` lies in `[1, T]`.
- `MatchedFilter.lean`: a Gaussian-gap proxy risk is minimized at `s = Δ/σ²`, independent of `T`, while its depth grows as `ln T`.
- `Thermometer.lean`: `dH/ds = −s·Var_p(c)`; entropy and effective key count fall strictly in `s`, so a target count fixes `s` uniquely.
- `IsotropicNull.lean`: an isotropic unit direction has cosine mean 0 and variance `1/D` against any fixed key.
- `PoincareBorel.lean`: `sqrt(D)` times that cosine converges to a standard normal.

`make verify` runs NumPy checks of the same statements, except
`PoincareBorel.lean`'s limit theorem.

## Tests

    make test

CPU only; no data, network or GPU needed.

## Citation

```bibtex
@article{xue2026attention,
  title         = {Attention Regulates Resolution, Not Sharpness: A Diffraction Limit for the Softmax Scale},
  author        = {Xue, Meiying and Wang, Yu and Zhou, Bing},
  journal       = {arXiv preprint arXiv:2612.29209},
  year          = {2026},
  eprint        = {2612.29209},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.29209}
}
```

## License

MIT; see `LICENSE`, which also credits the third-party code this builds on.
