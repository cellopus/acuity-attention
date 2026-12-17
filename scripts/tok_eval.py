"""
Compare the compression ratio (bytes per token) of the trained BPE tokenizer
with the GPT-2 and GPT-4 tokenizers, on a few sample texts and on the first
ClimbMix train and val row-groups.

    uv run python -m scripts.tok_eval [--vocab-size 32768]

The GPT-2 / GPT-4 encodings are fetched by tiktoken on first use.
"""

import argparse

from acuity.text.tokenizer import RustBPETokenizer
from acuity.text.config import TokenizerConfig
from acuity.text.data import ClimbMixDataset

parser = argparse.ArgumentParser(description="Compare tokenizer compression ratios")
parser.add_argument("--vocab-size", type=int, default=32768, help="vocabulary size of our tokenizer")
args = parser.parse_args()

# A piece of code
code_text = r"""
class BasicTokenizer(Tokenizer):

    def __init__(self):
        super().__init__()

    def train(self, text, vocab_size, verbose=False):
        assert vocab_size >= 256
        num_merges = vocab_size - 256

        # input text preprocessing
        text_bytes = text.encode("utf-8") # raw bytes
        ids = list(text_bytes) # list of integers in range 0..255

        # iteratively merge the most common pairs to create new tokens
        merges = {} # (int, int) -> int
        vocab = {idx: bytes([idx]) for idx in range(256)} # int -> bytes
        for i in range(num_merges):
            # count up the number of times every consecutive pair appears
            stats = get_stats(ids)
            # find the pair with the highest count
            pair = max(stats, key=stats.get)
            # mint a new token: assign it the next available id
            idx = 256 + i
            # replace all occurrences of pair in ids with idx
            ids = merge(ids, pair, idx)
            # save the merge
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            # prints
            if verbose:
                print(f"merge {i+1}/{num_merges}: {pair} -> {idx} ({vocab[idx]}) had {stats[pair]} occurrences")
""".strip()

math_text = r"""
\documentclass[12pt]{article}
\usepackage{amsmath,amsthm,amssymb}
\usepackage[margin=1in]{geometry}

\newtheorem{theorem}{Theorem}
\newtheorem*{remark}{Remark}

\begin{document}

\begin{center}
{\Large A Cute Identity: The Sum of Cubes is a Square}
\end{center}

\begin{theorem}
For every integer $n \ge 1$,
\[
\sum_{k=1}^{n} k^{3} \;=\; \left(\frac{n(n+1)}{2}\right)^{2}.
\]
\end{theorem}

\begin{proof}[Proof 1 (Induction)]
Let $S(n) = \sum_{k=1}^{n} k^3$. For $n=1$, $S(1)=1=(1\cdot 2/2)^2$, so the base case holds.

Assume $S(n)=\big(\tfrac{n(n+1)}{2}\big)^2$ for some $n\ge 1$.
Then
\[
S(n+1)
= S(n) + (n+1)^3
= \left(\frac{n(n+1)}{2}\right)^2 + (n+1)^3.
\]
Factor out $(n+1)^2$:
\[
S(n+1)
= (n+1)^2\left( \frac{n^2}{4} + (n+1) \right)
= (n+1)^2\left( \frac{n^2 + 4n + 4}{4} \right)
= (n+1)^2\left( \frac{(n+2)^2}{4} \right).
\]
Thus
\[
S(n+1)=\left(\frac{(n+1)(n+2)}{2}\right)^2,
\]
which matches the claimed formula with $n$ replaced by $n+1$. By induction, the identity holds for all $n\ge 1$.
\end{proof}

\begin{proof}[Proof 2 (Algebraic telescoping)]
Recall the binomial identity
\[
(k+1)^4 - k^4 = 4k^3 + 6k^2 + 4k + 1.
\]
Summing both sides from $k=0$ to $n$ telescopes:
\[
(n+1)^4 - 0^4
= \sum_{k=0}^{n}\big(4k^3 + 6k^2 + 4k + 1\big)
= 4\sum_{k=1}^{n}k^3 + 6\sum_{k=1}^{n}k^2 + 4\sum_{k=1}^{n}k + (n+1).
\]
Using the standard sums
\[
\sum_{k=1}^{n}k = \frac{n(n+1)}{2}
\quad\text{and}\quad
\sum_{k=1}^{n}k^2 = \frac{n(n+1)(2n+1)}{6},
\]
solve for $\sum_{k=1}^{n}k^3$ to get
\[
\sum_{k=1}^{n}k^3 = \left(\frac{n(n+1)}{2}\right)^2.
\]
\end{proof}

\begin{remark}
Geometrically, the identity says: ``adding up $1^3,2^3,\dots,n^3$ builds a perfect square’’—namely the square of the $n$th triangular number. This is why one sometimes calls it the \emph{sum-of-cubes is a square} phenomenon.
\end{remark}

\end{document}
""".strip()

science_text = r"""
Photosynthesis is a photochemical energy transduction process in which light-harvesting pigment–protein complexes within the thylakoid membranes of oxygenic phototrophs absorb photons and initiate charge separation at the reaction center, driving the linear electron transport chain from water to NADP⁺ via photosystem II, the cytochrome b₆f complex, and photosystem I, concomitantly generating a trans-thylakoid proton motive force utilized by chloroplastic ATP synthase. The light-dependent reactions produce ATP and NADPH, which fuel the Calvin–Benson–Bassham cycle in the stroma, wherein ribulose-1,5-bisphosphate is carboxylated by ribulose-1,5-bisphosphate carboxylase/oxygenase (RuBisCO) to form 3-phosphoglycerate, subsequently reduced and regenerated through a series of enzymatic steps, enabling net assimilation of CO₂ into triose phosphates and ultimately carbohydrates. This process is tightly regulated by photoprotective mechanisms, redox feedback, and metabolite flux, representing a central biochemical pathway coupling solar energy capture to the biosphere’s primary productivity.
""".strip()

# The tokenizer was trained on the train shards, so it has seen that data
train_docs = next(ClimbMixDataset.parquets_iter_batched(split="train"))
train_text = "\n".join(train_docs)
val_docs = next(ClimbMixDataset.parquets_iter_batched(split="val"))
val_text = "\n".join(val_docs)

all_text = [
    ("code", code_text),
    ("math", math_text),
    ("science", science_text),
    ("train", train_text),
]
if val_text:
    all_text.append(("val", val_text))

OURS = f"{args.vocab_size // 1024}K"
tokenizers = {
    "gpt2": RustBPETokenizer.from_pretrained("gpt2"),            # GPT-2 base model tokenizer
    "gpt4": RustBPETokenizer.from_pretrained("cl100k_base"),     # GPT-4 base model tokenizer
    OURS: RustBPETokenizer.from_directory(TokenizerConfig(vocab_size=args.vocab_size)),
}

tokenizer_results = {}
for tokenizer_name, tokenizer in tokenizers.items():
    tokenizer_results[tokenizer_name] = {}
    for name, text in all_text:
        encoded = tokenizer.encode(text)
        decoded = tokenizer.decode(encoded)
        assert decoded == text
        encoded_bytes = text.encode('utf-8')
        tokenizer_results[tokenizer_name][name] = {
            'bytes': len(encoded_bytes),
            'tokens': len(encoded),
            'ratio': len(encoded_bytes) / len(encoded),
        }

print("\nVocab sizes:")
for tokenizer_name, tokenizer in tokenizers.items():
    print(f"{tokenizer_name}: {tokenizer.get_vocab_size()}")


def print_comparison(baseline_name, baseline_results, ours_results):
    """Print a comparison table between a baseline tokenizer and ours."""
    print(f"\nComparison: {OURS} vs {baseline_name}")
    print("=" * 80)
    print(f"{'Text':<10} {'Bytes':<10} {baseline_name + ' tok':<12} {'ratio':<8} "
          f"{'ours tok':<10} {'ratio':<8} {'fewer tok %':<10}")
    print("-" * 80)
    for name, _ in all_text:
        b, o = baseline_results[name], ours_results[name]
        # positive = ours needs fewer tokens than the baseline
        relative_diff = (b['tokens'] - o['tokens']) / b['tokens'] * 100
        print(f"{name:<10} {b['bytes']:<10} {b['tokens']:<12} {b['ratio']:<8.2f} "
              f"{o['tokens']:<10} {o['ratio']:<8.2f} {relative_diff:+.1f}%")


for baseline in ("gpt2", "gpt4"):
    print_comparison(baseline, tokenizer_results[baseline], tokenizer_results[OURS])
