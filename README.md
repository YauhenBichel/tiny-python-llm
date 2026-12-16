# tiny-python-llm

A very small language model for Python code, trained from scratch: its own tokenizer, a GPT-style model of
1 to 30 million parameters, and an evaluation that fits a model of this size.

Status: the pipeline works end to end and is tested. The first real model, run `small-v3` (14M parameters,
trained on yserver on the standard library plus the project's site-packages: 6,473 files, 31.5M training
tokens), is published as [YauhenBichel/tiny-python-llm-14m](https://huggingface.co/YauhenBichel/tiny-python-llm-14m)
and benchmarked in [docs/BENCHMARK-2026-12-15-14m.md](docs/BENCHMARK-2026-12-15-14m.md).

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

### Tracking in MLflow

With `MLFLOW_TRACKING_URI` set and the `mlflow` extra installed (`uv sync --extra mlflow`, or
`pip install mlflow-skinny`), `tinypy train` logs straight into MLflow:

- parameters: the `model.*` and `train.*` settings, the parameter count and the device;
- metrics: `train_loss`, `val_loss` and `tokens_per_s` at every evaluation, `start_step` for each (re)start,
  `best_val_loss` at the end;
- a dataset input `tinypy-corpus-<data dir>` whose digest is the sha256 of a manifest of `train.bin`, `val.bin`
  and `tokenizer.json` (the manifest itself is the artifact `corpus-manifest.json`);
- the artifacts `checkpoint/ckpt.pt` and `checkpoint/log.jsonl` when all steps are done.

The run is the one named by `MLFLOW_RUN_ID` when it is set (as `yexp run` does; that run is left for its owner to
close), otherwise the run recorded in `<run>/mlflow_run_id`, so a resumed training continues its own run, otherwise a
new run in `MLFLOW_EXPERIMENT_NAME` (default `tiny-python-llm`). An MLflow error is reported once and turns tracking
off; training goes on. Without MLflow it prints `yexp:metric` lines on stderr instead, which `yexp run` logs.

### In a container (CPU)

The `Dockerfile` builds `tinypy-cpu`: Python 3.12 slim and uv, both pinned by digest, the CPU build of torch, this
package with the `mlflow` extra, and the configs. It runs as the numeric non-root user 10001, and its entrypoint is
`tinypy`, so a Kubernetes Job's `args` are the subcommand. Tag it by commit, never `latest`:

```bash
docker build -t tinypy-cpu:$(git rev-parse --short HEAD) .
docker run --rm -v "$PWD/work:/work" tinypy-cpu:<tag> train --config configs/smoke.toml \
  --data /work/data --run /work/runs/smoke --device cpu
TINYPY_IMAGE=tinypy-cpu:<tag> uv run pytest tests/test_docker_cpu.py   # data, tokenizer, train, sample in the image
```

The smoke test is skipped unless `TINYPY_IMAGE` is set. `TINYPY_CONTAINER_CLI` picks docker, nerdctl or podman.

## What is in it

| File | What it does |
|---|---|
| `src/tinypy/data.py` | collects Python files, drops files that do not parse, splits train and validation by file |
| `src/tinypy/tok.py` | byte-level BPE tokenizer, trained on the training text only |
| `src/tinypy/model.py` | the model: embeddings, N transformer blocks, tied output layer |
| `src/tinypy/train.py` | training loop with checkpoints, a log file and a time budget |
| `src/tinypy/tracking.py` | optional MLflow tracking of a training run: parameters, metrics, corpus manifest, checkpoint |
| `src/tinypy/evaluate.py` | validation loss, and how many generated function bodies are valid Python |
| `src/tinypy/bench.py` | `tinypy bench`: HumanEval, MBPP, completion probes, cost and contamination, with a sandbox for generated code |
| `src/tinypy/lm.py` | one interface over the models the benchmark compares: this project's GPT, a Hugging Face GPT-2, an n-gram |
| `bench-results/` | benchmark results as JSON, with the command behind each number |
| `Dockerfile` | the `tinypy-cpu` image: CPU torch, non-root, entrypoint `tinypy` |
| `configs/` | `smoke` (about 1M parameters), `small` (about 14M), `base` (about 29M) |

## What to expect

A model of this size learns the shape of Python: indentation, `def`, `return`, common names. It does not
solve programming tasks. The published reference: a 12M-parameter model trained on 159 GB of Python passed
2 % of HumanEval (the Codex paper).

Measured for `small-v3`, against codeparrot-small (111M parameters) and a 4-gram counted on the same data
(full results, causes and the experiments that would test them in the benchmark doc):

| | small-v3 (14M) | codeparrot-small | 4-gram |
|---|---|---|---|
| HumanEval pass@1, greedy | 0.6 % (1/164) | 4.3 % | 0 % |
| MBPP pass@1, greedy | 0 % | 0 % | 0 % |
| Bits per character on held-out code | 0.496 | 0.302 | 1.197 |
| Next token top-1: whitespace / identifiers | 93.8 % / 60.1 % | 93.7 % / 73.1 % | 79.5 % / 23.3 % |
| Indents the line after `def` | 99.0 % | 98.8 % | 91.0 % |
| Greedy function body parses | 38.0 % | 74.5 % | 0 % |
| CPU tokens/s, peak memory | 520, 449 MB | 81, 3,052 MB | 4,639, 1,874 MB |

- **It is good at** sub-line completion: indentation, closing strings and brackets (never with the wrong
  bracket in 500 cases), and finishing one line of library-style code (11 % exactly right), cheaply on a CPU.
- **It fails at** writing functions and anything longer than a few lines. Over half of its HumanEval answers
  repeat one line, and after an MBPP task description it writes imports, because its training files start
  that way. Size, narrow data and no instruction-style training are the likely causes; context length and
  sampling were ruled out for these tasks.

## Benchmark

```bash
uv run tinypy bench sandbox                         # check the sandbox: canonical solutions must pass
uv run tinypy bench humaneval --models tiny,ngram --device cpu
uv run tinypy bench mbpp --models tiny,ngram --device cpu
uv run tinypy bench probes --models tiny,ngram --device cpu
uv run tinypy bench cost                            # CPU and MPS
uv run tinypy bench contam                          # overlap of the tasks with the training text
uv run tinypy bench report                          # merge the parts into bench-results/14m.json
```

It expects `--data data/py2` (the training split), the checkpoint at `--ckpt`, and HumanEval, MBPP and
codeparrot-small downloaded into `bench-data/<name>/` at the revisions recorded in the results JSON.
For a smoke test, `--limit 5 --samples 2` runs a task in seconds, and `--scale 0.05` runs the probes in
about 3 minutes on an M3 Pro. Generated programs run in a separate process with time, CPU and memory limits
and a socket guard. On macOS a `sandbox-exec` profile also denies network access and writes outside a
temporary folder. Elsewhere that profile is missing, so run the benchmark only in a disposable machine.

## License

The code is under the Apache License 2.0 (see `LICENSE`). Trained weights are a separate matter: they are
learned from the Python files they were trained on (the standard library under the PSF License, and
whatever packages sit in the chosen site-packages, each under its own licence), and any published weights
say which corpus they came from.
