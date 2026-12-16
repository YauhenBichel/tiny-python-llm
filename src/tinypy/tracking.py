"""MLflow tracking for a training run, on only when `MLFLOW_TRACKING_URI` is set (and mlflow-skinny is installed).

What one run records: the model and training settings as parameters, the losses and speed as metrics, the corpus
as a dataset input (its digest is the sha256 of a manifest of the files training reads), and at the end the
checkpoint and the log as artifacts.

Which run: `MLFLOW_RUN_ID` when it is set (`yexp run` creates the run, passes its id and closes it when the command
ends, so this module never closes it); otherwise the run whose id sits in the run directory's `mlflow_run_id` (a
resumed training continues its own run); otherwise a new run in `MLFLOW_EXPERIMENT_NAME` (default `tiny-python-llm`).

Tracking must never stop training: any MLflow error is reported once on stderr and turns tracking off for the run.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

CORPUS_FILES = ("train.bin", "val.bin", "tokenizer.json")   # what training reads: the tokens and their tokenizer
RUN_ID_FILE = "mlflow_run_id"
DEFAULT_EXPERIMENT = "tiny-python-llm"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def corpus_manifest(data_dir: Path) -> dict:
    """The files training reads, with their sizes and sha256, and one digest over all of them."""
    files = {name: {"bytes": (data_dir / name).stat().st_size, "sha256": sha256(data_dir / name)}
             for name in CORPUS_FILES if (data_dir / name).is_file()}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"name": data_dir.name, "files": files, "digest": digest}


def flatten(prefix: str, d: dict) -> dict[str, str]:
    return {f"{prefix}.{k}": str(v) for k, v in d.items()}


class Tracker:
    """A handle on one MLflow run; every method is a no-op once tracking is off."""

    def __init__(self, client: object | None, run_id: str | None, owned: bool) -> None:
        self.client, self.run_id, self.owned = client, run_id, owned

    @property
    def on(self) -> bool:
        return self.client is not None

    def _off(self, what: str, err: Exception) -> None:
        sys.stderr.write(f"tinypy: MLflow {what} failed, tracking is off for this run: {type(err).__name__}: {err}\n")
        self.client = None

    def params(self, values: dict[str, str]) -> None:
        if not self.on:
            return
        from mlflow.entities import Param
        try:
            have = self.client.get_run(self.run_id).data.params
            new = [Param(k, v[:500]) for k, v in values.items() if k not in have]   # a resumed run keeps its first values
            if new:
                self.client.log_batch(self.run_id, params=new)
        except Exception as err:  # noqa: BLE001 - tracking must never stop training
            self._off("logging parameters", err)

    def dataset(self, manifest: dict, source: Path) -> None:
        if not self.on:
            return
        from mlflow.entities import Dataset, DatasetInput, InputTag
        try:
            profile = json.dumps({name: f["bytes"] for name, f in manifest["files"].items()})
            ds = Dataset(name=f"tinypy-corpus-{manifest['name']}", digest=manifest["digest"][:12], source_type="local",
                         source=json.dumps({"uri": str(source)}), profile=profile)
            self.client.log_inputs(self.run_id, datasets=[DatasetInput(ds, tags=[InputTag("mlflow.data.context", "training")])])
            self.client.log_dict(self.run_id, manifest, "corpus-manifest.json")
            self.client.set_tag(self.run_id, "tinypy.corpus_digest", manifest["digest"])
        except Exception as err:  # noqa: BLE001
            self._off("logging the dataset", err)

    def metrics(self, values: dict[str, float], step: int) -> None:
        if not self.on:
            return
        from mlflow.entities import Metric
        try:
            now = int(time.time() * 1000)
            self.client.log_batch(self.run_id, metrics=[Metric(k, float(v), now, step) for k, v in values.items()])
        except Exception as err:  # noqa: BLE001
            self._off("logging metrics", err)

    def artifacts(self, paths: list[Path], folder: str) -> None:
        if not self.on:
            return
        try:
            for p in paths:
                if p.is_file():
                    self.client.log_artifact(self.run_id, str(p), folder)
        except Exception as err:  # noqa: BLE001
            self._off("uploading artifacts", err)

    def end(self, finished: bool) -> None:
        """Close the run only when this module opened it; a stopped run is KILLED until a resume reopens it."""
        if not self.on or not self.owned:
            return
        try:
            self.client.set_terminated(self.run_id, "FINISHED" if finished else "KILLED")
        except Exception as err:  # noqa: BLE001
            self._off("closing the run", err)


def start(run_dir: Path, run_name: str | None = None) -> Tracker:
    """The run to track into, or a tracker that does nothing when MLFLOW_TRACKING_URI is unset or MLflow is missing."""
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        return Tracker(None, None, owned=False)
    try:
        from mlflow.tracking import MlflowClient
    except ImportError:
        sys.stderr.write("tinypy: MLFLOW_TRACKING_URI is set but mlflow is not installed (pip install mlflow-skinny); not tracking\n")
        return Tracker(None, None, owned=False)
    try:
        client = MlflowClient(uri)
        given = os.environ.get("MLFLOW_RUN_ID")
        if given:
            client.get_run(given)                              # fail now, not at the first metric
            return Tracker(client, given, owned=False)
        id_file = run_dir / RUN_ID_FILE
        if id_file.is_file():
            rid = id_file.read_text().strip()
            client.update_run(rid, status="RUNNING")
            return Tracker(client, rid, owned=True)
        name = os.environ.get("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT)
        exp = client.get_experiment_by_name(name)
        exp_id = exp.experiment_id if exp else client.create_experiment(name)
        run = client.create_run(exp_id, run_name=run_name or run_dir.name, tags={"tinypy.run_dir": run_dir.name})
        run_dir.mkdir(parents=True, exist_ok=True)
        id_file.write_text(run.info.run_id + "\n")
        return Tracker(client, run.info.run_id, owned=True)
    except Exception as err:  # noqa: BLE001
        sys.stderr.write(f"tinypy: could not open an MLflow run at {uri}, not tracking: {type(err).__name__}: {err}\n")
        return Tracker(None, None, owned=False)
