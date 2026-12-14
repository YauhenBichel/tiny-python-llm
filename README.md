# tiny-python-llm

A very small language model for Python code, trained from scratch: its own tokenizer, a GPT-style model of
1 to 30 million parameters, and an evaluation that fits a model of this size.

Status: the pipeline works end to end and is tested. The first real run (`small`, 14M parameters) trains on
yserver on the standard library plus the project's site-packages: 6,473 files, 31.5M training tokens.

## Steps

```bash
uv sync
uv run tinypy data --data data                    # Python files -> train.txt and val.txt (default: the standard library)
uv run tinypy tokenizer --data data --vocab 8192  # train the tokenizer, encode the text to token ids
uv run tinypy train --config configs/small.toml --data data --run runs/small
uv run tinypy sample --run runs/small --data data --prompt "def add(a, b):\n"
uv run tinypy eval --run runs/small --data data
```

A bigger corpus: give several roots, e.g. the standard library and a site-packages directory
(`--root "$(python -c 'import sysconfig;print(sysconfig.get_paths()["stdlib"])')" --root .venv/lib/python3.12/site-packages`).

On yserver the GPU is shared through `gpu-lease`; the ROCm torch of `~/ace-step/.venv` runs it as is
(the lease's memory cap also counts GPU memory, so 8 GiB is too little for `small`; 16 GiB works):

```bash
gpu-lease run tiny-python-llm --memory 16 --no-evict -- env PYTHONPATH=src ~/ace-step/.venv/bin/python \
  -m tinypy.cli train --config configs/small.toml --data data/py2 --run runs/small
```

Training can be stopped at any time and started again with the same command: it continues from its last
checkpoint. Exit status 0 means all steps are done; 3 means it stopped early and should be run again.

## What is in it

| File | What it does |
|---|---|
| `src/tinypy/data.py` | collects Python files, drops files that do not parse, splits train and validation by file |
| `src/tinypy/tok.py` | byte-level BPE tokenizer, trained on the training text only |
| `src/tinypy/model.py` | the model: embeddings, N transformer blocks, tied output layer |
| `src/tinypy/train.py` | training loop with checkpoints, a log file and a time budget |
| `src/tinypy/evaluate.py` | validation loss, and how many generated function bodies are valid Python |
| `configs/` | `smoke` (about 1M parameters), `small` (about 14M), `base` (about 29M) |

## What to expect

A model of this size learns the shape of Python: indentation, `def`, `return`, common names. It does not
solve programming tasks. The published reference: a 12M-parameter model trained on 159 GB of Python passed
2 % of HumanEval (the Codex paper). This project measures what a small model can show: the loss on unseen
code, and the share of generated function bodies that parse.

## License

The code is under the Apache License 2.0 (see `LICENSE`). Trained weights are a separate matter: they are
learned from the Python files they were trained on (the standard library under the PSF License, and
whatever packages sit in the chosen site-packages, each under its own licence), and any published weights
say which corpus they came from.
