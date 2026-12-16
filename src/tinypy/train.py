"""Training: next-token prediction on the encoded corpus.

It can be stopped at any moment and started again: every `eval_every` steps, and when it is told to stop
(SIGTERM, Ctrl-C, or its time budget), it writes a checkpoint atomically and the next run continues from it.
Exit status 0 means the configured number of steps is done; 3 means it stopped early and wants to be run again.
"""
from __future__ import annotations

import json
import math
import os
import signal
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from . import tracking
from .model import GPT, Config


@dataclass
class TrainConfig:
    batch: int = 32
    steps: int = 2000
    lr: float = 6e-4
    warmup: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_batches: int = 20
    amp: bool = False            # mixed precision; off until measured on the GPU in use
    seed: int = 1337
    max_minutes: float = 0.0     # 0 = no time budget


def device() -> str:
    if torch.cuda.is_available():            # NVIDIA, and AMD through ROCm
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def batch(data: np.memmap, context: int, size: int, dev: str, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    starts = rng.integers(0, len(data) - context - 1, size)
    x = torch.from_numpy(np.stack([data[s:s + context].astype(np.int64) for s in starts]))
    y = torch.from_numpy(np.stack([data[s + 1:s + 1 + context].astype(np.int64) for s in starts]))
    return x.to(dev), y.to(dev)


def lr_at(step: int, t: TrainConfig) -> float:
    if step < t.warmup:
        return t.lr * (step + 1) / t.warmup
    progress = (step - t.warmup) / max(1, t.steps - t.warmup)
    return t.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, progress))))


@torch.no_grad()
def val_loss(model: GPT, data: np.memmap, t: TrainConfig, dev: str) -> float:
    model.eval()
    rng = np.random.default_rng(0)             # the same validation batches every time: losses are comparable
    losses = []
    for _ in range(t.eval_batches):
        x, y = batch(data, model.config.context, t.batch, dev, rng)
        losses.append(model(x, y)[1].item())
    model.train()
    return float(np.mean(losses))


def save(path: Path, model: GPT, opt: torch.optim.Optimizer, step: int, best: float, t: TrainConfig) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "best": best,
                "config": model.config.to_dict(), "train": asdict(t)}, tmp)
    with open(tmp, "rb") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def metric(name: str, value: float, step: int | None = None) -> None:
    """A `yexp:metric NAME VALUE [STEP]` line on stderr: `yexp run` logs it into the MLflow run, nothing else reads it."""
    sys.stderr.write(f"yexp:metric {name} {value:g}" + (f" {step}" if step is not None else "") + "\n")
    sys.stderr.flush()


def load_model(run: Path, dev: str = "cpu") -> tuple[GPT, dict]:
    ck = torch.load(run / "ckpt.pt", map_location=dev, weights_only=True)
    model = GPT(Config(**ck["config"])).to(dev)
    model.load_state_dict(ck["model"])
    return model, ck


def train(c: Config, t: TrainConfig, data_dir: Path, run: Path, dev: str | None = None) -> int:
    dev = dev or device()
    run.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(t.seed)
    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    model = GPT(c).to(dev)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": t.weight_decay}, {"params": other, "weight_decay": 0.0}],
                            lr=t.lr, betas=(0.9, 0.95))
    step, best = 0, float("inf")
    ckpt = run / "ckpt.pt"
    if ckpt.exists():                                      # continue where the last run stopped
        ck = torch.load(ckpt, map_location=dev, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
    rng = np.random.default_rng(t.seed + step)
    stop = {"now": False}
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.update(now=True))
    log = open(run / "log.jsonl", "a", encoding="utf-8")   # noqa: SIM115
    track = tracking.start(run)                            # MLflow, only when MLFLOW_TRACKING_URI is set
    track.params({**tracking.flatten("model", c.to_dict()), **tracking.flatten("train", asdict(t)),
                  "parameters": str(model.parameters_count()), "device": dev})
    track.dataset(tracking.corpus_manifest(data_dir), data_dir.resolve())
    track.metrics({"start_step": step}, step)

    def note(**row: object) -> None:
        log.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **row}) + "\n")
        log.flush()

    if step == 0:
        note(event="start", device=dev, parameters=model.parameters_count(), train_tokens=len(train_data), val_tokens=len(val_data),
             model=c.to_dict(), train=asdict(t))
    started, tokens_seen, last = time.time(), 0, time.time()
    use_amp = t.amp and dev == "cuda"
    model.train()
    while step < t.steps:
        for group in opt.param_groups:
            group["lr"] = lr_at(step, t)
        x, y = batch(train_data, c.context, t.batch, dev, rng)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
        opt.step()
        step += 1
        tokens_seen += t.batch * c.context
        out_of_time = t.max_minutes and (time.time() - started) / 60 >= t.max_minutes
        if step % t.eval_every == 0 or step == t.steps or stop["now"] or out_of_time:
            v = val_loss(model, val_data, t, dev)
            best = min(best, v)
            save(ckpt, model, opt, step, best, t)
            speed = int(tokens_seen / max(1e-9, time.time() - last))
            note(event="eval", step=step, train_loss=round(loss.item(), 4), val_loss=round(v, 4), tokens_per_second=speed)
            values = {"val_loss": round(v, 4), "train_loss": round(loss.item(), 4), "tokens_per_s": speed}
            if track.on:                                   # straight into the run; the yexp:metric lines would log them twice
                track.metrics(values, step)
            else:
                for name, value in values.items():
                    metric(name, value, step)
            tokens_seen, last = 0, time.time()
        if stop["now"] or out_of_time:
            note(event="stopped", step=step)
            log.close()
            track.end(finished=False)
            return 3
    note(event="done", step=step, best_val_loss=round(best, 4))
    log.close()
    track.metrics({"best_val_loss": round(best, 4)}, step)
    track.artifacts([ckpt, run / "log.jsonl"], "checkpoint")
    track.end(finished=True)
    return 0
