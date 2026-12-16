"""Smoke test of the tinypy-cpu image: the whole pipeline, on CPU, as the non-root user.

Skipped unless TINYPY_IMAGE names a built image, e.g.

    docker build -t tinypy-cpu:dev . && TINYPY_IMAGE=tinypy-cpu:dev uv run pytest tests/test_docker_cpu.py

The container CLI is TINYPY_CONTAINER_CLI, or the first of docker, nerdctl and podman on PATH. The corpus is the
image's own standard library `email` package, so the test needs no network and no data of its own.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

IMAGE = os.environ.get("TINYPY_IMAGE")
CLI = os.environ.get("TINYPY_CONTAINER_CLI") or next((c for c in ("docker", "nerdctl", "podman") if shutil.which(c)), None)
pytestmark = pytest.mark.skipif(not IMAGE or not CLI, reason="set TINYPY_IMAGE to a built tinypy-cpu image (and have a container CLI)")


def tinypy(work: Path, *args: str, timeout: float = 600) -> subprocess.CompletedProcess[str]:
    cmd = [CLI, "run", "--rm", "--network", "none", "-v", f"{work}:/work", IMAGE, *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


def test_the_image_runs_as_a_non_root_user() -> None:
    out = subprocess.run([CLI, "run", "--rm", "--entrypoint", "id", IMAGE, "-u"], capture_output=True, text=True, timeout=120, check=True)
    assert out.stdout.strip() == "10001"


def test_the_image_builds_data_trains_and_samples_on_cpu(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    work.chmod(0o777)                                       # the container user is 10001, not the test's user
    steps = [
        ("data", "--root", "/usr/local/lib/python3.12/email", "--data", "/work/data"),
        ("tokenizer", "--data", "/work/data", "--vocab", "400"),
    ]
    for args in steps:
        done = tinypy(work, *args)
        assert done.returncode == 0, done.stderr
    done = tinypy(work, "train", "--config", "configs/smoke.toml", "--data", "/work/data", "--run", "/work/runs/smoke",
                  "--device", "cpu", "--max-minutes", "0.2")
    assert done.returncode in (0, 3), done.stderr          # 3: stopped at the time limit, resumable
    assert (work / "runs" / "smoke" / "ckpt.pt").is_file()
    done = tinypy(work, "sample", "--run", "/work/runs/smoke", "--data", "/work/data", "--tokens", "20")
    assert done.returncode == 0 and done.stdout.strip(), done.stderr
