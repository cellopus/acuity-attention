"""Train the 32,768-entry BPE tokenizer on the ClimbMix training shards and cache
the per-token byte counts used by the bits-per-byte metric.

    uv run python -m scripts.tok_train

Reads the shards under ``$ACUITY_TEXT_DATA_DIR`` and writes the tokenizer and
its byte counts under ``$ACUITY_TEXT_TOKEN_DIR``.
"""
import os
import time
import argparse
import torch
from acuity.text.tokenizer import RustBPETokenizer
from acuity.text.config import TokenizerConfig
from acuity.text.data import ClimbMixDataset

parser = argparse.ArgumentParser(description='Train a BPE tokenizer')
parser.add_argument('--max-chars', type=int, default=2_000_000_000, help='Maximum characters to train on (default: 2B)')
parser.add_argument('--doc-cap', type=int, default=10_000, help='Maximum characters per document (default: 10,000)')
parser.add_argument('--vocab-size', type=int, default=32768, help='Vocabulary size (default: 32768 = 2^15)')
args = parser.parse_args()
print(f"max_chars: {args.max_chars:,}")
print(f"doc_cap: {args.doc_cap:,}")
print(f"vocab_size: {args.vocab_size:,}")

batched_iter = ClimbMixDataset.parquets_iter_batched(split="train")


def text_iterator():
    """
    1) Flatten the batches into a single iterator
    2) Crop every document to args.doc_cap characters
    3) Break when we've seen args.max_chars characters
    """
    nchars = 0
    for batch in batched_iter:
        for doc in batch:
            doc_text = doc
            if len(doc_text) > args.doc_cap:
                doc_text = doc_text[:args.doc_cap]
            nchars += len(doc_text)
            yield doc_text
            if nchars > args.max_chars:
                return


text_iter = text_iterator()

t0 = time.time()
tokconfig = TokenizerConfig(vocab_size=args.vocab_size)
os.makedirs(os.path.dirname(tokconfig.file_path), exist_ok=True)
tokenizer = RustBPETokenizer.train_from_iterator(text_iter, tokconfig)
t1 = time.time()
print(f"Training time: {t1 - t0:.2f}s")

tokenizer.save(tokconfig)

test_text = """Hello world! This is a test.
Numbers: 123, 4567, 89
Contractions: I'm, you're, it's
Special chars: @#$%^&*()
Unicode: 你好世界 🌍"""
encoded = tokenizer.encode(test_text)
decoded = tokenizer.decode(encoded)
assert decoded == test_text

# Cache a mapping from token id to the number of bytes of that token, so the
# validation loss can be reported as bits per byte, invariant to the vocab size.
vocab_size = tokenizer.get_vocab_size()
special_set = set(tokenizer.get_special_tokens())
token_strings = [tokenizer.decode([token_id]) for token_id in range(vocab_size)]
token_bytes = []
for token_id in range(vocab_size):
    token_str = token_strings[token_id]
    if token_str in special_set:
        token_bytes.append(0)
    else:
        token_bytes.append(len(token_str.encode("utf-8")))
token_bytes = torch.tensor(token_bytes, dtype=torch.int32, device='cpu')
torch.save(token_bytes, tokconfig.bytes_path)
print(f"Saved token_bytes to {tokconfig.bytes_path}")
