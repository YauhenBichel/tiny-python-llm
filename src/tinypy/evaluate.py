"""Evaluation that a very small model can be measured by.

  val loss, perplexity   how well it predicts the next token of code it has not seen
  syntax validity        of N function bodies it writes after a real `def` line from validation files,
                         how many parse as Python (`ast.parse`)

It is not HumanEval: a model of this size does not solve programming tasks, and saying so with a number
near zero teaches nothing. Valid syntax is the first thing a code model has to learn, and it can be counted.
"""
from __future__ import annotations

import ast
import math
import warnings
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from .data import END
from .model import GPT
from .train import TrainConfig, val_loss


def prompts(val_text: Path, limit: int) -> list[str]:
    """`def name(args):` lines of top-level functions in the validation files, each ending with a newline.

    Read from val.txt itself (files joined by END), not from the paths in val_files.txt: those are the paths on the
    machine that built the corpus, and a corpus copied to another machine would otherwise yield no prompts at all.
    """
    out: list[str] = []
    for source in val_text.read_text(encoding="utf-8").split(END):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(source)
        except (SyntaxError, ValueError, RecursionError):
            continue
        lines = source.splitlines()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.body and not node.decorator_list:
                head = "\n".join(lines[node.lineno - 1:node.body[0].lineno - 1])
                if head.rstrip().endswith(":") and len(head) < 300:
                    out.append(head.rstrip() + "\n")
            if len(out) >= limit:
                return out
    return out


def body_of(prompt: str, completion: str) -> str:
    """The function the model wrote: the prompt plus the completion up to the first line back at column 0."""
    kept = []
    for line in completion.splitlines():
        if line.strip() and not line[0].isspace():
            break
        kept.append(line)
    return prompt + "\n".join(kept).rstrip() + "\n"


def parses(code: str) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return False
    return bool(tree.body) and isinstance(tree.body[0], ast.FunctionDef) and len(tree.body[0].body) > 0


@torch.no_grad()
def syntax_validity(model: GPT, tok: Tokenizer, heads: list[str], dev: str, max_new: int = 96, temperature: float = 0.6,
                    seed: int = 0) -> tuple[float, list[str]]:
    torch.manual_seed(seed)
    stop = tok.token_to_id("<|endoffile|>")
    valid, samples = 0, []
    for head in heads:
        ids = torch.tensor([tok.encode(head).ids], dtype=torch.long, device=dev)
        out = model.generate(ids, max_new, temperature=temperature, top_k=40, stop=stop)
        text = tok.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=True)
        code = body_of(head, text)
        ok = parses(code)
        valid += ok
        if len(samples) < 5:
            samples.append(("VALID\n" if ok else "INVALID\n") + code)
    return (valid / len(heads) if heads else 0.0), samples


def evaluate(model: GPT, tok: Tokenizer, data_dir: Path, dev: str, functions: int = 200) -> dict:
    val = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    loss = val_loss(model, val, TrainConfig(batch=32, eval_batches=50), dev)
    heads = prompts(data_dir / "val.txt", functions)
    if not heads:                               # a rate over no functions is not 0, it is no measurement
        raise SystemExit(f"tinypy eval: no top-level `def` found in {data_dir / 'val.txt'}")
    rate, samples = syntax_validity(model, tok, heads, dev)
    return {"val_loss": round(loss, 4), "perplexity": round(math.exp(loss), 2), "functions": len(heads),
            "syntax_valid": round(rate, 3), "samples": samples}
