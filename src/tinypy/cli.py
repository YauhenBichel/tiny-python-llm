"""tinypy: build the data, train the tokenizer, train the model, sample from it, evaluate it.

  tinypy data [--root DIR ...] --data data          Python files -> train.txt, val.txt (default: the standard library)
  tinypy tokenizer --data data [--vocab 8192]       train the tokenizer, encode train.bin and val.bin
  tinypy train --config configs/small.toml --data data --run runs/small
  tinypy sample --run runs/small --data data --prompt "def add(a, b):\n"
  tinypy eval --run runs/small --data data
  tinypy bench {sandbox,humaneval,mbpp,probes,cost,contam,report} [--models tiny,codeparrot,ngram] [--device mps]
"""
from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path

import torch

from . import data as corpus
from . import tok as tokenizer
from .evaluate import evaluate
from .model import Config
from .train import TrainConfig, device, load_model, metric, train


def main(argv: list[str] | None = None) -> int:
    doc = (__doc__ or "").splitlines()
    ap = argparse.ArgumentParser(prog="tinypy", description=doc[0], epilog="\n".join(doc[2:]), formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("data")
    p.add_argument("--root", action="append", help="a directory of Python files; repeatable (default: the standard library)")
    p.add_argument("--data", required=True)
    p = sub.add_parser("tokenizer")
    p.add_argument("--data", required=True)
    p.add_argument("--vocab", type=int, default=8192)
    p = sub.add_parser("train")
    p.add_argument("--config", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--device")
    p.add_argument("--max-minutes", type=float)
    p = sub.add_parser("sample")
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--prompt", default="def ")
    p.add_argument("--tokens", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.6)
    p = sub.add_parser("eval")
    p.add_argument("--run", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--functions", type=int, default=200)
    p = sub.add_parser("bench", help="benchmark the model against baselines (see tinypy.bench)")
    from . import bench
    bench.add_arguments(p)
    a = ap.parse_args(argv)
    if a.cmd == "bench":
        return bench.main(a)
    d = Path(a.data)
    if a.cmd == "data":
        counts = corpus.build([Path(r) for r in a.root] if a.root else [corpus.stdlib()], d)
        print(json.dumps(counts))
        return 0
    if a.cmd == "tokenizer":
        t = tokenizer.train(d / "train.txt", d / "tokenizer.json", a.vocab)       # from the training text only
        n_train = tokenizer.encode_file(t, d / "train.txt", d / "train.bin")
        n_val = tokenizer.encode_file(t, d / "val.txt", d / "val.bin")
        print(json.dumps({"vocab": t.get_vocab_size(), "train_tokens": n_train, "val_tokens": n_val}))
        return 0
    if a.cmd == "train":
        with open(a.config, "rb") as fh:
            cfg = tomllib.load(fh)
        vocab = tokenizer.load(d / "tokenizer.json").get_vocab_size()
        t = TrainConfig(**cfg.get("train", {}))
        if a.max_minutes is not None:
            t.max_minutes = a.max_minutes
        return train(Config(vocab_size=vocab, **cfg.get("model", {})), t, d, Path(a.run), a.device)
    dev = device()
    model, ck = load_model(Path(a.run), dev)
    tk = tokenizer.load(d / "tokenizer.json")
    if a.cmd == "sample":
        prompt = a.prompt.encode().decode("unicode_escape")
        ids = torch.tensor([tk.encode(prompt).ids], dtype=torch.long, device=dev)
        out = model.generate(ids, a.tokens, temperature=a.temperature, stop=tk.token_to_id(corpus.END))
        sys.stdout.write(tk.decode(out[0].tolist(), skip_special_tokens=True) + "\n")
        return 0
    result = evaluate(model, tk, d, dev, a.functions)
    result.update(step=ck["step"], parameters=model.parameters_count())
    for name, key in (("val_loss", "val_loss"), ("perplexity", "perplexity"), ("parse_rate", "syntax_valid")):
        metric(name, result[key], ck["step"])
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
