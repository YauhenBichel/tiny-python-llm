"""Language models behind one small interface, so every benchmark runs the same code on each of them.

  TinyLM     this project's GPT (a checkpoint from `tinypy train`), with a key/value cache for generation
  GPT2LM     a GPT-2 checkpoint from the Hugging Face Hub (codeparrot-small), written here in plain torch:
             no `transformers`, so the benchmark depends on torch and the stdlib only
  NGramLM    a token 4-gram with stupid backoff, counted on the same train.bin as TinyLM

Each one has a tokenizer (`tokenizers.Tokenizer`), a context length, the text that marks the start of a file
the way its training data did, and three calls: `windows` (next-token scores over a long sequence),
`next_logits` (scores after one prefix) and `generate` (n continuations of one prompt).
"""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from .data import END
from .model import GPT

Stop = Callable[[str], int | None]          # given the decoded continuation, where to cut it (None: keep going)


class LM:
    name: str = "lm"
    tok: Tokenizer
    context: int
    eos: int | None
    file_start: str = ""                     # text the training data put before every file

    def encode(self, text: str) -> list[int]:
        return self.tok.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)

    # --- transformer models share this; NGramLM overrides it
    def _forward(self, ids: torch.Tensor, past: list | None, pos0: int) -> tuple[torch.Tensor, list]:
        raise NotImplementedError

    @property
    def device(self) -> str:
        raise NotImplementedError

    @torch.no_grad()
    def windows(self, ids: list[int], batch: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
        """For every position t >= 1 of `ids`: the top-5 predicted ids and log p(ids[t]). Shapes (T-1, 5), (T-1,).

        Windows of `context` tokens with a stride of half a context; each position is scored once, by the window
        where it has the most context (at least half a context, except at the start of the sequence).
        """
        n, c = len(ids), self.context
        top = torch.zeros((max(n - 1, 0), 5), dtype=torch.long)
        lp = torch.zeros(max(n - 1, 0))
        if n < 2:
            return top, lp
        half = c // 2
        starts = [0] if n <= c else list(range(0, n - c, half)) + [n - c]
        jobs = []                           # (start, first scored target index within window)
        done = 0                            # targets 1..done are scored
        for s in starts:
            first = max(done + 1 - s, 1)
            jobs.append((s, first))
            done = min(s + c, n) - 1
        t = torch.tensor(ids, dtype=torch.long)
        for i in range(0, len(jobs), batch):
            chunk = jobs[i:i + batch]
            width = min(c, n)
            x = torch.stack([t[s:s + width] for s, _ in chunk]).to(self.device)
            logits, _ = self._forward(x, None, 0)
            logp = F.log_softmax(logits.float(), dim=-1)
            for row, (s, first) in enumerate(chunk):
                tgt = t[s + first:s + width]                    # targets at window positions first..width-1
                pred = logp[row, first - 1:width - 1]
                lp[s + first - 1:s + width - 1] = pred.gather(1, tgt.to(pred.device)[:, None])[:, 0].cpu()
                top[s + first - 1:s + width - 1] = pred.topk(5, dim=-1).indices.cpu()
        return top, lp

    @torch.no_grad()
    def next_logits(self, ids: list[int]) -> torch.Tensor:
        ids = ids[-self.context:]
        logits, _ = self._forward(torch.tensor([ids], dtype=torch.long, device=self.device), None, 0)
        return logits[0, -1].float().cpu()

    @torch.no_grad()
    def generate(self, ids: list[int], max_new: int, n: int = 1, temperature: float = 0.0, top_p: float = 1.0,
                 stop: Stop | None = None, seed: int = 0) -> list[str]:
        """n continuations of `ids` (decoded text, cut by `stop`). temperature 0 is greedy.

        The prompt is read once and its cache copied n times. When prompt + output would pass the context, the
        model re-reads the last 3/4 of a context and goes on, like `GPT.generate` does without a cache.
        """
        gen = torch.Generator().manual_seed(seed)
        ids = ids[-(self.context - 1):]
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        logits, past = self._forward(x, None, 0)
        past = [(k.expand(n, -1, -1, -1).contiguous(), v.expand(n, -1, -1, -1).contiguous()) for k, v in past]
        last = logits[:, -1].float().expand(n, -1)
        pos = len(ids)
        out: list[list[int]] = [[] for _ in range(n)]
        cut: list[int | None] = [None] * n
        seqs = torch.tensor(ids, dtype=torch.long).expand(n, -1).clone()
        for step in range(max_new):
            nxt = _pick(last.cpu(), temperature, top_p, gen)
            for i in range(n):
                if cut[i] is None:
                    out[i].append(int(nxt[i]))
                    if self.eos is not None and int(nxt[i]) == self.eos:
                        cut[i] = len(self.decode(out[i]))
            if stop is not None and (step % 4 == 3 or step == max_new - 1):
                for i in range(n):
                    if cut[i] is None:
                        cut[i] = stop(self.decode(out[i]))
            if all(c is not None for c in cut):
                break
            seqs = torch.cat([seqs, nxt[:, None]], dim=1)
            if pos >= self.context:                         # the cache is full: re-read the recent tokens
                keep = self.context * 3 // 4
                logits, past = self._forward(seqs[:, -keep:].to(self.device), None, 0)
                pos = keep
            else:
                logits, past = self._forward(nxt[:, None].to(self.device), past, pos)
                pos += 1
            last = logits[:, -1].float()
        texts = [self.decode(o) for o in out]
        return [t if c is None else t[:c] for t, c in zip(texts, cut, strict=True)]


def _pick(logits: torch.Tensor, temperature: float, top_p: float, gen: torch.Generator) -> torch.Tensor:
    if temperature <= 0:
        return logits.argmax(-1)
    probs = F.softmax(logits / temperature, dim=-1)
    if top_p < 1.0:
        sp, si = probs.sort(dim=-1, descending=True)
        drop = sp.cumsum(-1) - sp > top_p                  # keep the smallest set whose mass reaches top_p
        sp = sp.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, si, sp)
    return torch.multinomial(probs, 1, generator=gen)[:, 0]


# ------------------------------------------------------------------------------------------------ tiny model

class TinyLM(LM):
    """A `tinypy train` checkpoint. Uses GPT's own modules; only the cached attention is written here."""

    def __init__(self, ckpt: Path, tokenizer: Path, device: str = "cpu", name: str = "tiny-python-llm-14m") -> None:
        from .model import Config
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.model = GPT(Config(**ck["config"]))
        self.model.load_state_dict(ck["model"])
        self.model.to(device).eval()
        self.step, self.name, self._dev = ck.get("step"), name, device
        self.tok = Tokenizer.from_file(str(tokenizer))
        self.context = self.model.config.context
        self.eos = self.tok.token_to_id(END)
        self.file_start = END + "\n"                        # data.build writes END + newline between files

    @property
    def device(self) -> str:
        return self._dev

    def _forward(self, ids: torch.Tensor, past: list | None, pos0: int) -> tuple[torch.Tensor, list]:
        m = self.model
        b, t = ids.shape
        x = m.tokens(ids) + m.positions(torch.arange(pos0, pos0 + t, device=ids.device))
        new = []
        for i, blk in enumerate(m.blocks):
            a = blk.attn
            h = blk.norm1(x)
            q, k, v = (y.view(b, t, a.heads, -1).transpose(1, 2) for y in a.qkv(h).split(x.shape[-1], dim=2))
            if past is not None:
                k, v = torch.cat([past[i][0], k], dim=2), torch.cat([past[i][1], v], dim=2)
            new.append((k, v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=past is None)
            x = x + a.out(y.transpose(1, 2).contiguous().view(b, t, -1))
            x = x + blk.mlp(blk.norm2(x))
        return m.head(m.norm(x)), new


# --------------------------------------------------------------------------------------------- GPT-2 (Hub)

class _GPT2(torch.nn.Module):
    """GPT-2 as `transformers` defines it, for loading its weights: Conv1D layers (x @ W + b), tanh GELU,
    learned positions, tied output. `scale_attn_by_inverse_layer_idx` divides layer i's scores by i + 1."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        self.n_head, self.width = cfg["n_head"], cfg["n_embd"]
        self.inv_layer = bool(cfg.get("scale_attn_by_inverse_layer_idx", False))
        self.eps = cfg.get("layer_norm_epsilon", 1e-5)
        self.params: dict[str, torch.Tensor] = {}

    def load(self, state: dict[str, torch.Tensor], device: str) -> None:
        for key, value in state.items():
            key = key.removeprefix("transformer.")
            if key.endswith(".attn.bias") or key.endswith(".attn.masked_bias"):   # causal-mask buffers
                continue
            self.params[key] = value.float().to(device)

    def _ln(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return F.layer_norm(x, (self.width,), self.params[f"{name}.weight"], self.params[f"{name}.bias"], self.eps)

    def forward(self, ids: torch.Tensor, past: list | None, pos0: int) -> tuple[torch.Tensor, list]:
        p, b, t = self.params, *ids.shape
        x = p["wte.weight"][ids] + p["wpe.weight"][pos0:pos0 + t]
        new = []
        for i in range(self.cfg["n_layer"]):
            h = self._ln(x, f"h.{i}.ln_1")
            qkv = h @ p[f"h.{i}.attn.c_attn.weight"] + p[f"h.{i}.attn.c_attn.bias"]
            q, k, v = (y.view(b, t, self.n_head, -1).transpose(1, 2) for y in qkv.split(self.width, dim=2))
            if past is not None:
                k, v = torch.cat([past[i][0], k], dim=2), torch.cat([past[i][1], v], dim=2)
            new.append((k, v))
            scale = 1.0 / math.sqrt(q.shape[-1]) / ((i + 1) if self.inv_layer else 1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=past is None, scale=scale)
            y = y.transpose(1, 2).contiguous().view(b, t, -1)
            x = x + (y @ p[f"h.{i}.attn.c_proj.weight"] + p[f"h.{i}.attn.c_proj.bias"])
            h = self._ln(x, f"h.{i}.ln_2")
            h = F.gelu(h @ p[f"h.{i}.mlp.c_fc.weight"] + p[f"h.{i}.mlp.c_fc.bias"], approximate="tanh")
            x = x + (h @ p[f"h.{i}.mlp.c_proj.weight"] + p[f"h.{i}.mlp.c_proj.bias"])
        return self._ln(x, "ln_f") @ p["wte.weight"].T, new


class GPT2LM(LM):
    def __init__(self, folder: Path, device: str = "cpu", name: str | None = None) -> None:
        cfg = json.loads((folder / "config.json").read_text())
        assert cfg.get("model_type") == "gpt2", f"{folder}: only GPT-2 checkpoints are supported"
        self.net = _GPT2(cfg)
        self.net.load(torch.load(folder / "pytorch_model.bin", map_location="cpu", weights_only=True), device)
        self.name, self._dev = name or folder.name, device
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.context = cfg["n_positions"]
        self.eos = cfg.get("eos_token_id")
        self.file_start = ""                               # files are joined by EOS; evaluated without it, as published

    @property
    def device(self) -> str:
        return self._dev

    def parameters_count(self) -> int:
        return sum(v.numel() for k, v in self.net.params.items() if k != "lm_head.weight")   # tied to wte

    def _forward(self, ids: torch.Tensor, past: list | None, pos0: int) -> tuple[torch.Tensor, list]:
        return self.net(ids, past, pos0)


# ------------------------------------------------------------------------------------------------- n-gram

class NGramLM(LM):
    """Token n-gram, stupid backoff (Brants et al. 2007): S(w | ctx) = c(ctx w) / c(ctx) for the longest
    context seen, times 0.4 for each step back. Scores are normalised over the vocabulary to sample and to
    compute a cross-entropy; the ranking (top-1, top-5) does not depend on that.

    Counts are kept as sorted int64 keys (13 bits per token, so up to 4 tokens of an 8,192 vocabulary) in torch
    tensors: the continuations of a context are one contiguous range found by binary search.
    """
    BITS = 13

    def __init__(self, train_bin: Path, tokenizer: Path, n: int = 4, alpha: float = 0.4, limit: int | None = None) -> None:
        self.tok = Tokenizer.from_file(str(tokenizer))
        self.vocab = self.tok.get_vocab_size()
        assert self.vocab <= 1 << self.BITS and n * self.BITS < 63
        raw = bytearray(train_bin.read_bytes() if limit is None else train_bin.read_bytes()[:2 * limit])
        data = torch.frombuffer(raw, dtype=torch.int16).to(torch.int64) & 0xFFFF
        self.n, self.alpha, self.name = n, alpha, f"{n}-gram (stupid backoff)"
        self.context, self.eos, self.file_start = 4096, self.tok.token_to_id(END), END + "\n"
        self.train_tokens = len(data)
        self.unigram = torch.bincount(data, minlength=self.vocab).double()
        self.tables: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for k in range(2, n + 1):
            key = torch.zeros(len(data) - k + 1, dtype=torch.int64)
            for j in range(k):
                key = (key << self.BITS) | data[j:len(data) - k + 1 + j]
            uniq, counts = torch.unique(key, return_counts=True)          # sorted
            self.tables[k] = (uniq, counts.double())

    @property
    def device(self) -> str:
        return "cpu"

    def scores(self, ctx: list[int]) -> torch.Tensor:
        """Normalised stupid-backoff distribution over the vocabulary after `ctx`."""
        s = self.unigram / self.unigram.sum() * self.alpha ** (self.n - 1)
        for k in range(2, self.n + 1):
            if len(ctx) < k - 1:
                break
            c = 0
            for tid in ctx[-(k - 1):]:
                c = (c << self.BITS) | tid
            uniq, counts = self.tables[k]
            lo, hi = torch.searchsorted(uniq, torch.tensor([c << self.BITS, (c + 1) << self.BITS])).tolist()
            if hi > lo:
                words = uniq[lo:hi] & ((1 << self.BITS) - 1)
                cnt = counts[lo:hi]
                s[words] = cnt / cnt.sum() * self.alpha ** (self.n - k)
        return s / s.sum()

    def windows(self, ids: list[int], batch: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(ids)
        top = torch.zeros((max(n - 1, 0), 5), dtype=torch.long)
        lp = torch.zeros(max(n - 1, 0))
        for t in range(1, n):
            p = self.scores(ids[max(0, t - self.n + 1):t])
            top[t - 1] = p.topk(5).indices
            lp[t - 1] = math.log(float(p[ids[t]]))
        return top, lp

    def next_logits(self, ids: list[int]) -> torch.Tensor:
        return self.scores(ids[-(self.n - 1):]).log().float()

    def generate(self, ids: list[int], max_new: int, n: int = 1, temperature: float = 0.0, top_p: float = 1.0,
                 stop: Stop | None = None, seed: int = 0) -> list[str]:
        gen = torch.Generator().manual_seed(seed)
        texts = []
        for _ in range(n):
            seq, out, cut = list(ids), [], None
            for step in range(max_new):
                tid = int(_pick(self.next_logits(seq)[None], temperature, top_p, gen)[0])
                out.append(tid)
                seq.append(tid)
                if tid == self.eos:
                    cut = len(self.decode(out))
                    break
                if stop is not None and step % 4 == 3 and (cut := stop(self.decode(out))) is not None:
                    break
            text = self.decode(out)
            if cut is None and stop is not None:
                cut = stop(text)
            texts.append(text if cut is None else text[:cut])
        return texts
