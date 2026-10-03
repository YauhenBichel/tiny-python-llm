"""A tiny classifier for py-harness: which of its twelve intents is this task?

py-harness decides the intent of a request ("the totals come out one too low" is a bug report) with a
sentence embedding from a 1.2 GB model behind Ollama plus logistic regression; when that model is not
installed it falls back to regular expressions. This trains a model of well under a million parameters, from
scratch, for the same decision, so the decision can ship inside py-harness and run on any machine.

Two models, both small enough to run without a GPU:
  bag          the mean of token vectors, then a linear layer (like fastText): runs in pure Python in microseconds
  transformer  a small transformer that reads the tokens in both directions, mean-pooled, then a linear layer
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from torch import nn

PAD = "<|pad|>"


def read(path: Path) -> list[tuple[str, str]]:
    return [(r["task"], r["intent"]) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines()) if r.get("task")]


def tokenizer(texts: list[str], vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator((t.lower() for t in texts), trainers.BpeTrainer(
        vocab_size=vocab_size, special_tokens=[PAD], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    return tok


def encode(tok: Tokenizer, texts: list[str], max_len: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [tok.encode(t.lower()).ids[:max_len] for t in texts]
    width = max(len(r) for r in rows)
    ids = torch.zeros((len(rows), width), dtype=torch.long)           # PAD is id 0
    mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r)
        mask[i, :len(r)] = True
    return ids, mask


class Bag(nn.Module):
    def __init__(self, vocab: int, width: int, classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.emb, self.drop, self.out = nn.Embedding(vocab, width, padding_idx=0), nn.Dropout(dropout), nn.Linear(width, classes)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = (self.emb(ids) * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.out(self.drop(x))


class Small(nn.Module):
    def __init__(self, vocab: int, width: int, classes: int, layers: int = 2, heads: int = 4, max_len: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, width, padding_idx=0), nn.Embedding(max_len, width)
        layer = nn.TransformerEncoderLayer(width, heads, 2 * width, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.drop, self.out = nn.Dropout(dropout), nn.Linear(width, classes)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        x = self.enc(x, src_key_padding_mask=~mask)
        x = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return self.out(self.drop(x))


def fit(kind: str, train: list[tuple[str, str]], evals: dict[str, list[tuple[str, str]]], vocab_size: int = 1500, width: int = 64,
        epochs: int = 60, lr: float = 3e-3, seed: int = 0) -> dict:
    """Train one classifier from random weights on `train`; report accuracy on each split in `evals`."""
    torch.manual_seed(seed)
    labels = sorted({y for _, y in train})
    index = {y: i for i, y in enumerate(labels)}
    tok = tokenizer([t for t, _ in train], vocab_size)                 # from the training tasks only
    x, m = encode(tok, [t for t, _ in train])
    y = torch.tensor([index[label] for _, label in train])
    model: nn.Module = Bag(tok.get_vocab_size(), width, len(labels)) if kind == "bag" else Small(tok.get_vocab_size(), width, len(labels))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * ((len(train) + 31) // 32))
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(train)).split(32):
            loss = F.cross_entropy(model(x[batch], m[batch]), y[batch], label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    out: dict = {"kind": kind, "parameters": sum(p.numel() for p in model.parameters()), "vocab": tok.get_vocab_size(), "seed": seed}
    with torch.no_grad():
        for name, rows in evals.items():
            known = [(t, label) for t, label in rows if label in index]
            xe, me = encode(tok, [t for t, _ in known])
            pred = model(xe, me).argmax(-1)
            gold = torch.tensor([index[label] for _, label in known])
            out[name] = round((pred == gold).float().mean().item(), 3)
            out[f"{name}_n"] = len(known)
    return out
