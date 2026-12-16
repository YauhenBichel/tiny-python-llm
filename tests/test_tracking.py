"""MLflow tracking of a training run, against a local file store: no server, made-up code only."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytest.importorskip("mlflow")
from mlflow.tracking import MlflowClient  # noqa: E402

from tinypy import data, tok, tracking  # noqa: E402
from tinypy.model import Config  # noqa: E402
from tinypy.train import TrainConfig, train  # noqa: E402

CODE = "def add(a, b):\n    return a + b\n\n\nclass Box:\n    def __init__(self):\n        self.items = []\n"
MODEL = Config(vocab_size=400, context=32, layers=2, heads=2, width=64)


def settings(**kw: float) -> TrainConfig:
    return TrainConfig(**{"batch": 8, "steps": 20, "lr": 3e-3, "warmup": 2, "eval_every": 10, "eval_batches": 2, **kw})


@pytest.fixture(scope="module")
def corpus(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("src")
    for i in range(30):
        (root / f"m{i}.py").write_text(CODE.replace("add", f"add_{i}").replace("Box", f"Box{i}") + f"\nN_{i} = {i}\n")
    out = tmp_path_factory.mktemp("data")
    data.build([root], out)
    t = tok.train(out / "train.txt", out / "tokenizer.json", vocab_size=400)
    tok.encode_file(t, out / "train.txt", out / "train.bin")
    tok.encode_file(t, out / "val.txt", out / "val.bin")
    return out


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MlflowClient:
    uri = (tmp_path / "mlruns").as_uri()
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")             # mlflow-skinny has no SQL store for tests
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    return MlflowClient(uri)


def test_without_a_tracking_uri_nothing_is_tracked_and_yexp_lines_are_printed(
        corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    run = tmp_path / "run"
    assert train(MODEL, settings(), corpus, run, dev="cpu") == 0
    assert not (run / tracking.RUN_ID_FILE).exists()
    assert "yexp:metric val_loss" in capsys.readouterr().err


def test_a_run_records_params_metrics_the_corpus_and_the_checkpoint(
        corpus: Path, tmp_path: Path, store: MlflowClient, capsys: pytest.CaptureFixture[str]) -> None:
    run_dir = tmp_path / "small"
    assert train(MODEL, settings(), corpus, run_dir, dev="cpu") == 0
    rid = (run_dir / tracking.RUN_ID_FILE).read_text().strip()
    run = store.get_run(rid)
    assert store.get_experiment(run.info.experiment_id).name == tracking.DEFAULT_EXPERIMENT
    assert run.info.status == "FINISHED" and run.info.run_name == "small"
    assert run.data.params["model.width"] == "64" and run.data.params["train.steps"] == "20"
    assert [m.step for m in store.get_metric_history(rid, "val_loss")] == [10, 20]
    assert "best_val_loss" in run.data.metrics
    (inp,) = run.inputs.dataset_inputs
    assert inp.dataset.digest == tracking.corpus_manifest(corpus)["digest"][:12] and inp.dataset.source_type == "local"
    files = {a.path for a in store.list_artifacts(rid)} | {a.path for a in store.list_artifacts(rid, "checkpoint")}
    assert {"corpus-manifest.json", "checkpoint/ckpt.pt", "checkpoint/log.jsonl"} <= files
    assert "yexp:metric" not in capsys.readouterr().err                # yexp would log every metric twice


def test_a_stopped_run_is_continued_in_the_same_mlflow_run(corpus: Path, tmp_path: Path, store: MlflowClient) -> None:
    run_dir = tmp_path / "resume"
    assert train(MODEL, settings(max_minutes=1e-9), corpus, run_dir, dev="cpu") == 3
    rid = (run_dir / tracking.RUN_ID_FILE).read_text().strip()
    assert store.get_run(rid).info.status == "KILLED"
    assert train(MODEL, settings(), corpus, run_dir, dev="cpu") == 0
    assert (run_dir / tracking.RUN_ID_FILE).read_text().strip() == rid
    assert store.get_run(rid).info.status == "FINISHED"
    assert [m.value for m in store.get_metric_history(rid, "start_step")] == [0, 1]


def test_a_run_opened_by_yexp_is_used_and_left_open(
        corpus: Path, tmp_path: Path, store: MlflowClient, monkeypatch: pytest.MonkeyPatch) -> None:
    exp = store.create_experiment("made-up-experiment")
    rid = store.create_run(exp, run_name="from-yexp").info.run_id
    monkeypatch.setenv("MLFLOW_RUN_ID", rid)
    run_dir = tmp_path / "yexp"
    assert train(MODEL, settings(), corpus, run_dir, dev="cpu") == 0
    run = store.get_run(rid)
    assert run.info.status == "RUNNING"                                 # yexp closes it, with the exit code
    assert run.data.params["model.layers"] == "2" and len(store.get_metric_history(rid, "val_loss")) == 2
    assert not (run_dir / tracking.RUN_ID_FILE).exists()


def test_the_corpus_digest_follows_the_tokens(corpus: Path, tmp_path: Path) -> None:
    copy = tmp_path / "copy"
    copy.mkdir()
    for name in tracking.CORPUS_FILES:
        shutil.copy(corpus / name, copy / name)
    before = tracking.corpus_manifest(copy)
    assert before["digest"] == tracking.corpus_manifest(corpus)["digest"] and set(before["files"]) == set(tracking.CORPUS_FILES)
    with open(copy / "train.bin", "ab") as fh:
        fh.write(b"\x00\x00")
    assert tracking.corpus_manifest(copy)["digest"] != before["digest"]


def test_an_unreachable_server_does_not_stop_training(
        corpus: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")    # nothing listens on the discard port
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    monkeypatch.delenv("MLFLOW_RUN_ID", raising=False)
    assert train(MODEL, settings(), corpus, tmp_path / "offline", dev="cpu") == 0
    assert "not tracking" in capsys.readouterr().err
