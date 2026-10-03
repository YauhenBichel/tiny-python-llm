"""The tokenizer: byte-level BPE trained on the training text only.

Byte-level means every string can be encoded (no unknown token) and decoding gives the exact text back, which
code needs: indentation and newlines are part of the program. BPE then learns the frequent pieces itself:
four spaces, `self.`, `def `, `return `. The vocabulary is small (default 8,192) because the model is small.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .data import END


def train(text_file: Path, out: Path, vocab_size: int = 8192) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)   # GPT-2 word splitting: runs of spaces stay together
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=[END], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    tok.train([str(text_file)], trainer)
    out.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(out))
    return tok


def load(path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def encode_file(tok: Tokenizer, text_file: Path, out: Path, chunk_chars: int = 2_000_000) -> int:
    """Encode a text file into a flat array of uint16 token ids on disk. Returns the number of tokens."""
    assert tok.get_vocab_size() <= 65536, "token ids are stored as uint16"
    total = 0
    with open(text_file, encoding="utf-8") as src, open(out, "wb") as dst:
        pending = ""
        while True:
            block = src.read(chunk_chars)
            pending += block
            if block:
                cut = pending.rfind("\n") + 1          # encode whole lines only, so no token is split across chunks
                if cut == 0:
                    continue
                piece, pending = pending[:cut], pending[cut:]
            else:
                piece, pending = pending, ""
            if piece:
                ids = np.asarray(tok.encode(piece).ids, dtype=np.uint16)
                ids.tofile(dst)
                total += len(ids)
            if not block:
                break
    return total
