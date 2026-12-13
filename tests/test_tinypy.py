"""The whole pipeline on a few small files, on the CPU: data, tokenizer, model, training, evaluation."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from tinypy import cli, data, evaluate, tok
from tinypy.model import GPT, Config
from tinypy.train import TrainConfig, load_model, lr_at, train

CODE = '''def add(a, b):
    """Return the sum."""
    return a + b


def greet(name):
    if not name:
        return "hello"
    return "hello " + name


class Counter:
    def __init__(self):
        self.n = 0

    def inc(self):
        self.n += 1
        return self.n
'''


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A source tree of 40 valid files, one broken file and one duplicate, built and tokenized once."""
    root = tmp_path_factory.mktemp("src")
    for i in range(40):
        (root / f"mod_{i}.py").write_text(CODE.replace("add", f"add_{i}").replace("Counter", f"Counter{i}") + f"\nVALUE_{i} = {i}\n")
    (root / "broken.py").write_text("def broken(:\n    pass\n")
    (root / "copy.py").write_text((root / "mod_0.py").read_text())
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "junk.py").write_text("x = 1\n")
    out = tmp_path_factory.mktemp("data")
    counts = data.build([root], out)
    assert counts["train_files"] + counts["val_files"] == 40 and counts["skipped"] == 2 and counts["val_files"] >= 1
    t = tok.train(out / "train.txt", out / "tokenizer.json", vocab_size=400)
    tok.encode_file(t, out / "train.txt", out / "train.bin")
    tok.encode_file(t, out / "val.txt", out / "val.bin")
    return out


def test_no_file_is_in_both_splits_and_the_split_is_stable(corpus: Path) -> None:
    train_text, val_text = (corpus / "train.txt").read_text(), (corpus / "val.txt").read_text()
    names = [Path(p).stem for p in (corpus / "val_files.txt").read_text().split()]
    for name in names:
        i = name.split("_")[1]
        assert f"VALUE_{i} = {i}\n" in val_text and f"VALUE_{i} = {i}\n" not in train_text
    assert "def broken" not in train_text + val_text and "junk" not in train_text + val_text
    root = Path((corpus / "val_files.txt").read_text().split()[0]).parent
    assert [data.is_validation(root / f"{n}.py", root) for n in names] == [True] * len(names)


def test_a_root_inside_site_packages_is_read_but_dirs_below_it_are_skipped(tmp_path: Path) -> None:
    root = tmp_path / "lib" / "site-packages"
    (root / "pkg" / "__pycache__").mkdir(parents=True)
    (root / "pkg" / "mod.py").write_text(CODE)
    (root / "pkg" / "__pycache__" / "junk.py").write_text("x = 1\n")
    assert [p.name for p in data.python_files(root)] == ["mod.py"]


def test_the_tokenizer_gives_code_back_exactly(corpus: Path) -> None:
    t = tok.load(corpus / "tokenizer.json")
    for text in (CODE, "x = {'a': [1, 2]}\n\tif x:\n\t\tpass  # tabs\n", "naïve = 'ключ'\n"):
        assert t.decode(t.encode(text).ids) == text
    assert t.encode(data.END).ids == [t.token_to_id(data.END)]
    ids = np.fromfile(corpus / "val.bin", dtype=np.uint16)
    assert t.decode(ids.tolist(), skip_special_tokens=False) == (corpus / "val.txt").read_text()
    assert len(t.encode("        return self.n").ids) < len("        return self.n")       # it learned pieces, not bytes


def test_the_model_starts_at_chance_and_counts_its_parameters() -> None:
    c = Config(vocab_size=400, context=32, layers=2, heads=2, width=64)
    m = GPT(c)
    x, y = torch.randint(0, 400, (4, 32)), torch.randint(0, 400, (4, 32))   # targets unrelated to inputs: chance is ln(400)
    logits, loss = m(x, y)
    assert logits.shape == (4, 32, 400) and abs(loss.item() - math.log(400)) < 0.5
    per_block = 4 * 64 * 64 + 2 * 64 + 2 * 64 + (64 * 256 + 256) + (256 * 64 + 64)
    assert m.parameters_count() == 400 * 64 + 32 * 64 + 2 * per_block + 2 * 64
    out = m.generate(torch.zeros((1, 1), dtype=torch.long), max_new=10, stop=None)
    assert out.shape == (1, 11)
    with pytest.raises(AssertionError):
        m(torch.zeros((1, 33), dtype=torch.long))


def test_training_learns_stops_and_continues(corpus: Path, tmp_path: Path) -> None:
    c = Config(vocab_size=400, context=32, layers=2, heads=2, width=64)
    t = TrainConfig(batch=16, steps=120, lr=3e-3, warmup=10, eval_every=40, eval_batches=4)
    run = tmp_path / "run"
    assert train(c, t, corpus, run, dev="cpu") == 0
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    evals = [r for r in rows if r["event"] == "eval"]
    assert rows[0]["event"] == "start" and rows[-1]["event"] == "done" and [r["step"] for r in evals] == [40, 80, 120]
    assert evals[-1]["val_loss"] < evals[0]["val_loss"] < math.log(400)            # it learns
    assert not list(run.glob("*.tmp"))
    t.steps = 200                                                                  # run again with more steps: it continues
    assert train(c, t, corpus, run, dev="cpu") == 0
    later = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in later if r["event"] == "eval"][-2:] == [160, 200] and sum(r["event"] == "start" for r in later) == 1
    early = tmp_path / "early"                                                      # out of time: a checkpoint, and "run me again"
    assert train(c, TrainConfig(batch=16, steps=10_000, eval_every=5000, eval_batches=2, max_minutes=1e-9), corpus, early, dev="cpu") == 3
    model, ck = load_model(early)
    assert ck["step"] == 1 and model.parameters_count() > 0
    assert lr_at(0, t) < lr_at(9, t) and lr_at(t.steps, t) == pytest.approx(t.lr * 0.1)


def test_a_function_body_is_cut_and_judged() -> None:
    head = "def f(x):\n"
    assert evaluate.body_of(head, "    return x + 1\n\nprint(f(2))\n    more") == "def f(x):\n    return x + 1\n"
    assert evaluate.parses("def f(x):\n    return x + 1\n")
    for bad in ("def f(x):\n", "def f(x):\n    return (x +\n", "x = 1\n"):
        assert not evaluate.parses(bad)


# The pattern `yexp` (runbook/tools/yexp) matches; the lines must stay in this shape for MLflow to see them.
YEXP_METRIC = re.compile(r"^yexp:metric\s+(\S+)\s+([-+0-9.eE]+|nan|inf)(?:\s+(\d+))?\s*$")


def test_the_command_line_end_to_end(corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = tmp_path / "c.toml"
    cfg.write_text("[model]\nlayers = 2\nheads = 2\nwidth = 64\ncontext = 64\n[train]\nbatch = 16\nsteps = 150\nlr = 3e-3\nwarmup = 10\n"
                   "eval_every = 75\neval_batches = 4\n")
    run = tmp_path / "run"
    assert cli.main(["train", "--config", str(cfg), "--data", str(corpus), "--run", str(run), "--device", "cpu"]) == 0
    metrics = [m.groups() for m in map(YEXP_METRIC.match, capsys.readouterr().err.splitlines()) if m]
    assert {(n, s) for n, _, s in metrics} == {(n, s) for n in ("val_loss", "train_loss", "tokens_per_s") for s in ("75", "150")}
    assert cli.main(["sample", "--run", str(run), "--data", str(corpus), "--prompt", "def add_1(a, b):\\n", "--tokens", "20"]) == 0
    assert capsys.readouterr().out.startswith("def add_1(a, b):\n")
    assert cli.main(["eval", "--run", str(run), "--data", str(corpus), "--functions", "10"]) == 0
    out = capsys.readouterr()
    result = json.loads(out.out)                                   # stdout stays plain JSON
    names = {m.group(1) for m in map(YEXP_METRIC.match, out.err.splitlines()) if m and m.group(3) == "150"}
    assert names == {"val_loss", "perplexity", "parse_rate"}
    assert result["functions"] >= 1 and 0 <= result["syntax_valid"] <= 1 and result["perplexity"] < 400 and result["step"] == 150


def test_eval_prompts_come_from_val_text_not_from_paths(corpus: Path) -> None:
    """A corpus copied to another machine: val_files.txt names paths that do not exist there."""
    (corpus / "val_files.txt").write_text("/nowhere/a.py\n")
    heads = evaluate.prompts(corpus / "val.txt", 5)
    assert heads and all(h.startswith("def ") and h.endswith(":\n") for h in heads)
