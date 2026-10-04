"""The training text: Python source files, split into train and validation BY FILE.

The first corpus is the Python standard library of the interpreter that runs this: every machine has it, and
its licence (PSF) allows it. Other corpora are directories of .py files given by path.

A file goes to validation or training by a hash of its path, so the split is the same on every run and no
file is ever in both. Files that do not parse as Python are left out: the model should learn valid code.
"""
from __future__ import annotations

import ast
import hashlib
import sysconfig
import warnings
from collections.abc import Iterator
from pathlib import Path

SKIP_DIRS = {"site-packages", "__pycache__", "idlelib", "turtledemo", "lib2to3", ".git", ".venv", "node_modules"}
END = "<|endoffile|>"          # written between files; the tokenizer keeps it as one token


def stdlib() -> Path:
    return Path(sysconfig.get_paths()["stdlib"])


def python_files(root: Path, max_bytes: int = 200_000) -> Iterator[Path]:
    """Every .py file under root that is worth learning from: not huge, not generated data tables."""
    for path in sorted(root.rglob("*.py")):
        if SKIP_DIRS & set(path.relative_to(root).parts):   # below root only: a root may itself be site-packages
            continue
        try:
            if 0 < path.stat().st_size <= max_bytes:
                yield path
        except OSError:
            continue


def read_valid(path: Path) -> str | None:
    """The file's text if it is valid Python in UTF-8, else None."""
    try:
        text = path.read_text(encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(text)
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        return None
    return text


def is_validation(path: Path, root: Path, every: int = 20) -> bool:
    """One file in `every`, chosen by its path: stable across runs and machines."""
    digest = hashlib.sha256(str(path.relative_to(root)).encode()).digest()
    return int.from_bytes(digest[:4], "big") % every == 0


def build(roots: list[Path], out: Path, every: int = 20) -> dict[str, int]:
    """Write out/train.txt and out/val.txt (files joined by END) and out/val_files.txt. Returns counts."""
    out.mkdir(parents=True, exist_ok=True)
    counts = {"train_files": 0, "val_files": 0, "train_bytes": 0, "val_bytes": 0, "skipped": 0}
    seen: set[str] = set()
    with open(out / "train.txt", "w", encoding="utf-8") as train, open(out / "val.txt", "w", encoding="utf-8") as val, \
            open(out / "val_files.txt", "w", encoding="utf-8") as names:
        for root in roots:
            for path in python_files(root):
                text = read_valid(path)
                key = hashlib.sha256((text or "").encode()).hexdigest()
                if text is None or key in seen:          # not Python, or the same file again
                    counts["skipped"] += 1
                    continue
                seen.add(key)
                part = "val" if is_validation(path, root, every) else "train"
                (val if part == "val" else train).write(text.rstrip("\n") + "\n" + END + "\n")
                counts[f"{part}_files"] += 1
                counts[f"{part}_bytes"] += len(text.encode())
                if part == "val":
                    names.write(str(path) + "\n")
    return counts
