# Changelog

## Unreleased

### Added

- `tinypy train` logs into MLflow when `MLFLOW_TRACKING_URI` is set: parameters, losses and speed, the corpus as a
  dataset input (sha256 manifest of `train.bin`, `val.bin` and `tokenizer.json`) and the checkpoint as an artifact.
  It joins the run in `MLFLOW_RUN_ID` (`yexp run`), or continues its own run after a resume. Optional extra `mlflow`
  (mlflow-skinny); tracking errors never stop training.
- `Dockerfile` for the `tinypy-cpu` image (digest-pinned Python 3.12 slim and uv, CPU torch 2.14.1, the `mlflow`
  extra, non-root user 10001, entrypoint `tinypy`) and `tests/test_docker_cpu.py`, a smoke test of the whole
  pipeline in the image, skipped unless `TINYPY_IMAGE` names a built image.
