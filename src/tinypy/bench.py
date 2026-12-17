"""Benchmark: what a 14M-parameter code model can and cannot do, measured next to two baselines.

  humaneval / mbpp   functional correctness: pass@1 (greedy) and pass@10 (n=20, T=0.8, top-p 0.95, unbiased
                     estimator). Generated code runs only in a child process (see `run_sandboxed`).
  probes             code completion on the run's own validation files: next token by kind, next line,
                     indentation after `def`, closing brackets and quotes, `ast.parse` validity, identifier recall
  cost               size, parameters, tokens/s and first-token latency at batch 1, peak memory, CPU and MPS
  contam             HumanEval / MBPP function names and solution lines found in the training text

Each section writes one part file (bench-raw/parts/<section>-<model>.json); `report` merges the parts into the
committed result file. Large generations go to bench-raw/, which is not committed.
"""
from __future__ import annotations

import ast
import contextlib
import io
import json
import keyword
import math
import os
import platform
import random
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import tokenize
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from .data import END
from .evaluate import body_of, parses, prompts
from .lm import LM

# ----------------------------------------------------------------------------------------------- sandbox

SITECUSTOMIZE = '''\
import socket as _s
def _refuse(*a, **k):
    raise OSError("network is disabled in the benchmark sandbox")
class _NoSocket(_s.socket):
    def __init__(self, *a, **k):
        _refuse()
_s.socket = _NoSocket
_s.create_connection = _refuse
_s.getaddrinfo = _refuse
_s.socketpair = _refuse
'''

HARNESS = '''\
import importlib.util, os, resource, sys
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("sitecustomize", os.path.join(here, "sitecustomize.py"))
spec.loader.exec_module(importlib.util.module_from_spec(spec))
def limit(name, value):
    what = getattr(resource, name, None)
    if what is None:
        return
    try:
        resource.setrlimit(what, (value, value))
    except (ValueError, OSError):
        pass
limit("RLIMIT_CPU", {cpu})
limit("RLIMIT_FSIZE", {fsize})
limit("RLIMIT_AS", {mem})
limit("RLIMIT_DATA", {mem})
limit("RLIMIT_NPROC", 0)
limit("RLIMIT_CORE", 0)
def watch():                         # macOS ignores RLIMIT_AS: stop the program when its resident memory passes the limit
    import time
    scale = 1 if sys.platform == "darwin" else 1024
    while True:
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale > {mem}:
            sys.stderr.write("MemoryError: over the sandbox memory limit\\n")
            sys.stderr.flush()
            os._exit(3)
        time.sleep(0.05)
import threading
threading.Thread(target=watch, daemon=True).start()
with open(sys.argv[1], encoding="utf-8") as fh:
    code = compile(fh.read(), "program.py", "exec")
exec(code, {{"__name__": "__main__"}})
'''

DEAD = "http://127.0.0.1:9"                 # the discard port: nothing listens there


def _sandbox_profile(folder: str) -> str:
    return ('(version 1)(allow default)(deny network*)(deny file-write*)'
            f'(allow file-write* (subpath "{folder}") (literal "/dev/null"))')


def run_sandboxed(program: str, timeout: float = 5.0, cpu: int = 5, mem: int = 1 << 30, fsize: int = 1 << 20) -> dict:
    """Run `program` in a child Python: isolated mode (-I) without site (-S), a fresh temp dir as cwd and HOME,
    proxies pointed at a dead port, sockets refused by a sitecustomize the harness loads before the program,
    resource limits (CPU seconds, address space, file size, no new processes), a wall-clock timeout that kills
    the process group, and on macOS a `sandbox-exec` profile that denies network and writes outside the folder.

    Returns {"passed": bool, "status": "passed" | "failed" | "timeout", "detail": last stderr line}.
    """
    with tempfile.TemporaryDirectory(prefix="tinypy-bench-") as tmp:
        folder = os.path.realpath(tmp)
        Path(folder, "sitecustomize.py").write_text(SITECUSTOMIZE)
        Path(folder, "harness.py").write_text(HARNESS.format(cpu=cpu, fsize=fsize, mem=mem))
        Path(folder, "program.py").write_text(program)
        env = {"PATH": "/usr/bin:/bin", "HOME": folder, "TMPDIR": folder, "LANG": "C.UTF-8",
               "http_proxy": DEAD, "https_proxy": DEAD, "all_proxy": DEAD, "HTTP_PROXY": DEAD,
               "HTTPS_PROXY": DEAD, "ALL_PROXY": DEAD, "no_proxy": "", "NO_PROXY": ""}
        cmd = [sys.executable, "-I", "-S", "harness.py", "program.py"]
        if sys.platform == "darwin" and shutil.which("sandbox-exec"):
            cmd = ["sandbox-exec", "-p", _sandbox_profile(folder), *cmd]
        proc = subprocess.Popen(cmd, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, start_new_session=True)
        try:
            _, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill(proc)
            return {"passed": False, "status": "timeout", "detail": ""}
        lines = err.decode("utf-8", "replace").strip().splitlines()
        ok = proc.returncode == 0
        return {"passed": ok, "status": "passed" if ok else "failed", "detail": lines[-1][:200] if lines else ""}


def _kill(proc: subprocess.Popen) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, 9)
    proc.communicate()


def run_many(programs: list[str], workers: int = 8, timeout: float = 5.0) -> list[dict]:
    """run_sandboxed over a list; identical programs run once."""
    unique = list(dict.fromkeys(programs))
    with ThreadPoolExecutor(workers) as pool:
        done = dict(zip(unique, pool.map(lambda p: run_sandboxed(p, timeout), unique), strict=True))
    return [done[p] for p in programs]


# --------------------------------------------------------------------------------------- functional tasks

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al. 2021): 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def stopper(stops: Iterable[str]) -> Callable[[str], int | None]:
    stops = list(stops)

    def cut(text: str) -> int | None:
        found = [i for s in stops if (i := text.find(s)) >= 0]
        return min(found) if found else None
    return cut


HUMANEVAL_STOPS = ["\nclass", "\ndef", "\n#", "\nif", "\nprint"]
MBPP_STOPS = ["\nclass", "\nassert", '\n"""', "\nprint", "\nif"]


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def tasks(name: str, bench_data: Path) -> list[dict]:
    """Problems as {id, prompt, program(completion) -> str, stops}. The prompt's last newline is left for the
    model to write, so no model starts in the middle of a whitespace token."""
    out = []
    if name == "humaneval":
        for p in load_jsonl(bench_data / "humaneval" / "test.jsonl"):
            prompt = p["prompt"].rstrip("\n")
            out.append({"id": p["task_id"], "prompt": prompt, "stops": HUMANEVAL_STOPS,
                        "suffix": "\n\n" + p["test"] + f"\n\ncheck({p['entry_point']})\n",
                        "canonical": p["prompt"] + p["canonical_solution"]})
    elif name == "mbpp":
        for p in load_jsonl(bench_data / "mbpp" / "sanitized-test.jsonl"):
            prompt = f'"""\n{p["prompt"]}\n{p["test_list"][0]}\n"""'
            tests = "\n".join(p["test_imports"] + p["test_list"])
            out.append({"id": p["task_id"], "prompt": prompt, "stops": MBPP_STOPS,
                        "suffix": "\n\n" + tests + "\n", "canonical_code": p["code"]})
    else:
        raise ValueError(name)
    return out


def program_of(task: dict, completion: str) -> str:
    if "canonical" in task:                                     # HumanEval: the prompt holds the signature
        return task["prompt"] + completion + task["suffix"]
    return completion.lstrip("\n") + task["suffix"]             # MBPP: the completion is the whole function


def canonical_program(task: dict) -> str:
    if "canonical" in task:
        return task["canonical"] + task["suffix"]
    return task["canonical_code"] + task["suffix"]


def run_tasks(lm: LM, name: str, bench_data: Path, raw: Path, n: int = 20, k: int = 10, max_new: int = 256,
              temperature: float = 0.8, top_p: float = 0.95, seed: int = 1234, limit: int | None = None,
              sample: bool = True, log: Callable[[str], None] = print) -> dict:
    items = tasks(name, bench_data)[:limit]
    keep = lm.context - 128 if lm.context <= 512 else lm.context - max_new
    rows, truncated = [], 0
    t0 = time.time()
    for i, t in enumerate(items):
        ids = lm.encode(lm.file_start + t["prompt"])
        truncated += len(ids) > keep
        ids = ids[-keep:]
        stop = stopper(t["stops"])
        greedy = lm.generate(ids, max_new, n=1, temperature=0.0, stop=stop, seed=seed + i)[0]
        samples = lm.generate(ids, max_new, n=n, temperature=temperature, top_p=top_p, stop=stop, seed=seed + i) if sample else []
        rows.append({"id": t["id"], "greedy": greedy, "samples": samples})
        if i % 20 == 0:
            log(f"{lm.name} {name} {i}/{len(items)} {time.time() - t0:.0f}s")
    programs = [program_of(t, r["greedy"]) for t, r in zip(items, rows, strict=True)]
    programs += [program_of(t, s) for t, r in zip(items, rows, strict=True) for s in r["samples"]]
    results = iter(run_many(programs))
    for r in rows:
        r["greedy_result"] = next(results)
    for r in rows:
        r["sample_results"] = [next(results) for _ in r["samples"]]
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / f"{name}-{_slug(lm.name)}.jsonl", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    p1 = sum(r["greedy_result"]["passed"] for r in rows) / len(rows)
    out = {"problems": len(rows), "pass@1_greedy": p1, "solved_greedy": [r["id"] for r in rows if r["greedy_result"]["passed"]],
           "prompts_truncated": truncated, "prompt_tokens_kept": keep, "max_new": max_new, "seed": seed,
           "greedy_status": _count(r["greedy_result"]["status"] for r in rows),
           "greedy_parses": sum(_parses_module(program_of(t, r["greedy"]).split(t["suffix"])[0])
                                for t, r in zip(items, rows, strict=True)) / len(rows),
           "seconds": round(time.time() - t0, 1)}
    if sample:
        cs = [sum(x["passed"] for x in r["sample_results"]) for r in rows]
        out.update({"n": n, "temperature": temperature, "top_p": top_p,
                    f"pass@{k}": sum(pass_at_k(n, c, k) for c in cs) / len(rows) if n >= k else None,
                    "pass@1_sampled": sum(pass_at_k(n, c, 1) for c in cs) / len(rows),
                    "solved_any_sample": [r["id"] for r, c in zip(rows, cs, strict=True) if c > 0]})
    return out


def check_canonical(name: str, bench_data: Path) -> dict:
    """The sandbox must pass the reference solutions, or a 0 would mean nothing."""
    items = tasks(name, bench_data)
    res = run_many([canonical_program(t) for t in items])
    failed = [t["id"] for t, r in zip(items, res, strict=True) if not r["passed"]]
    return {"problems": len(items), "canonical_passed": len(items) - len(failed), "canonical_failed": failed}


def _parses_module(code: str) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return False
    return True


def _count(xs: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for x in xs:
        out[x] += 1
    return dict(out)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


# ------------------------------------------------------------------------------------------ token kinds

KINDS = ("identifier", "keyword", "operator", "number", "string_comment", "whitespace")


def char_kinds(source: str) -> list[str] | None:
    """The kind of every character of `source`, from `tokenize`; None if the file does not tokenize.
    Characters no token covers (spaces, blank lines) are whitespace; NEWLINE, NL, INDENT, DEDENT too."""
    kinds = ["whitespace"] * len(source)
    starts = [0]
    for line in source.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    string_types = {tokenize.STRING, tokenize.COMMENT}
    for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"):
        if hasattr(tokenize, name):
            string_types.add(getattr(tokenize, name))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            toks = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        return None
    for tk in toks:
        if tk.type == tokenize.NAME:
            kind = "keyword" if keyword.iskeyword(tk.string) else "identifier"
        elif tk.type == tokenize.OP:
            kind = "operator"
        elif tk.type == tokenize.NUMBER:
            kind = "number"
        elif tk.type in string_types:
            kind = "string_comment"
        else:
            continue
        (r0, c0), (r1, c1) = tk.start, tk.end
        a, b = starts[r0 - 1] + c0, starts[r1 - 1] + c1
        kinds[a:b] = [kind] * (b - a)
    return kinds


def token_kind(text: str, kinds: list[str], start: int, end: int) -> str:
    """A token's kind is the kind of its first non-whitespace character; all-whitespace tokens are whitespace."""
    for i in range(start, min(end, len(text))):
        if not text[i].isspace():
            return kinds[i]
    return "whitespace"


# ------------------------------------------------------------------------------------- bracket lexer

OPEN, CLOSE = "([{", ")]}"
PAIR = dict(zip(CLOSE, OPEN, strict=True))


class Lexer:
    """The lexer used by the probes: Python brackets and strings. A string opens at a quote; if the next two
    characters are the same quote it is triple-quoted (an empty string '' followed by anything else closes)."""

    def __init__(self) -> None:
        self.stack: list[str] = []
        self.quote: str | None = None
        self.comment = False
        self.escape = False
        self.pending = ""          # quotes seen right after a string opened, to tell '' from '''

    def copy(self) -> Lexer:
        c = Lexer()
        c.stack, c.quote, c.comment, c.escape, c.pending = list(self.stack), self.quote, self.comment, self.escape, self.pending
        return c

    @property
    def in_short_string(self) -> bool:
        return self.quote is not None and len(self.quote) == 1 and self.pending == ""

    def feed(self, ch: str) -> str | None:
        """One character. Returns 'mismatch' for a closer that does not match the innermost open bracket,
        'unterminated' when a newline ends a short string, 'closed_string' when a string closes."""
        if self.pending:                                   # just after an opening quote q (pending == q or qq)
            q = self.pending[0]
            if ch == q and len(self.pending) == 1:
                self.pending += ch                         # '' so far: empty string, or the start of '''
                return None
            if ch == q and len(self.pending) == 2:
                self.quote, self.pending = q * 3, ""       # '''
                return None
            if len(self.pending) == 2:                     # '' then something else: an empty string, closed
                self.quote, self.pending = None, ""
                return self.feed(ch)
            self.pending = ""                              # q then another character: a short string
        if self.comment:
            self.comment = ch != "\n"
            return None
        if self.quote is not None:
            return self._in_string(ch)
        if ch == "#":
            self.comment = True
        elif ch in "'\"":
            self.quote, self.pending = ch, ch
        elif ch in OPEN:
            self.stack.append(ch)
        elif ch in CLOSE:
            if not self.stack or self.stack[-1] != PAIR[ch]:
                return "mismatch"
            self.stack.pop()
        return None

    def _in_string(self, ch: str) -> str | None:
        q = self.quote or ""
        if self.escape:
            self.escape = False
            return None
        if ch == "\\":
            self.escape = True
            return None
        if len(q) == 1:
            if ch == "\n":
                self.quote = None
                return "unterminated"
            if ch == q:
                self.quote = None
                return "closed_string"
            return None
        self._tail = getattr(self, "_tail", "") + ch
        if self._tail.endswith(q):
            self.quote, self._tail = None, ""
            return "closed_string"
        self._tail = self._tail[-2:]
        return None


def brackets_closed(state: Lexer, completion: str) -> dict:
    """From the state at the cut, does the completion close every bracket open there (in order, with the
    matching closer)? And the innermost one?"""
    lex, depth = state.copy(), len(state.stack)
    inner = False
    for ch in completion:
        if lex.feed(ch) == "mismatch":
            return {"all": False, "inner": inner, "mismatch": True}
        if len(lex.stack) < depth:
            inner = True
        if not lex.stack:
            return {"all": True, "inner": True, "mismatch": False}
    return {"all": False, "inner": inner, "mismatch": False}


def string_closed(state: Lexer, completion: str) -> bool:
    lex = state.copy()
    for ch in completion:
        r = lex.feed(ch)
        if r == "closed_string":
            return True
        if r == "unterminated":
            return False
    return False


# ---------------------------------------------------------------------------------------------- distance

def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def edit_similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return 1.0 - levenshtein(a, b) / max(len(a), len(b))


# ---------------------------------------------------------------------------------------------- probes

def val_files(val_txt: Path) -> list[str]:
    """The validation files as written by data.build: each one is text + newline + END + newline."""
    parts = val_txt.read_text(encoding="utf-8").split(END + "\n")
    return [p for p in parts if p.strip()]


def _byte_values() -> dict[str, int]:
    """GPT-2's byte-level alphabet, inverted: the character a token string uses for each byte -> the byte."""
    bs = [*range(ord("!"), ord("~") + 1), *range(ord("\u00a1"), ord("\u00ac") + 1), *range(ord("\u00ae"), ord("\u00ff") + 1)]
    cs, extra = list(bs), 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(bs, cs, strict=True)}


BYTE_OF = _byte_values()


def offsets(lm: LM, text: str) -> tuple[list[int], list[tuple[int, int]]]:
    """Token ids of `text` and each token's character span, start inclusive. Computed from the bytes each token
    stands for, because the tokenizer's own offsets drop a token's leading space and give both halves of a
    split multi-byte character the same span. A token that starts inside a character gets start -1."""
    ids = lm.encode(text)
    special = {t.content for t in lm.tok.get_added_tokens_decoder().values()}
    data = text.encode("utf-8")
    char_at = [0] * (len(data) + 1)                    # byte index -> index of the character it belongs to
    first = [False] * (len(data) + 1)                  # byte index starts a character
    pos = 0
    for i, ch in enumerate(text):
        n = len(ch.encode("utf-8"))
        first[pos] = True
        char_at[pos:pos + n] = [i] * n
        pos += n
    char_at[pos], first[pos] = len(text), True
    spans, b = [], 0
    for t in ids:
        piece = lm.tok.id_to_token(t)
        size = len(piece.encode("utf-8")) if piece in special else len(piece)
        start = char_at[b] if first[b] else -1
        b = min(b + size, len(data))
        end = char_at[b] if first[b] else char_at[b] + 1
        spans.append((start, end))
    if b != len(data):
        raise ValueError(f"{lm.name}: token bytes ({b}) do not add up to the text ({len(data)})")
    return ids, spans


class Probe:
    """Shared machinery: a tiny-tokenizer view of each validation file decides the cut points, so that every
    model is given the same characters (its own tokenizer then reads them)."""

    def __init__(self, files: list[str], ref: LM) -> None:
        self.files, self.ref = files, ref

    def prefix(self, f: int, cut: int, tokens: int) -> str:
        """The `tokens` reference tokens of file f before character `cut`, as text; the file-start marker is the
        model's job (see `prompt`)."""
        start = max(0, cut - 24 * tokens)                  # far more characters than `tokens` tokens need
        text = self.files[f][start:cut]
        ids, spans = offsets(self.ref, text)
        if len(ids) <= tokens:
            return text
        starts = [a for a, _ in spans[-tokens:] if a >= 0]
        return text[starts[0]:]

    @staticmethod
    def prompt(lm: LM, source: str, piece: str) -> list[int]:
        start = lm.file_start if source.startswith(piece) else ""
        return lm.encode(start + piece)


def next_token_files(ref: LM, files: list[str], budget: int) -> list[str]:
    """Whole validation files that lex, in order, until `budget` tokens of the reference (tiny) tokenizer.
    Every model is scored on these same files, so bits per character compare across tokenizers."""
    chosen, used = [], 0
    for src in files:
        if used >= budget:
            break
        if char_kinds(src) is None:
            continue
        chosen.append(src)
        used += len(ref.encode(ref.file_start + src))
    return chosen


def probe_next_token(lms: list[LM], files: list[str], budget: int = 100_000, ref: LM | None = None) -> dict:
    """Top-1 / top-5 next-token accuracy by token kind, on the files `next_token_files` picks with `ref`
    (default: the first model). Each model is scored on its own tokens; top-k and nll per token compare
    only between models that share a tokenizer, bits per character compare across all of them."""
    files = next_token_files(ref or lms[0], files, budget)
    chars = sum(len(f) for f in files)
    out = {}
    for lm in lms:
        hits: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])      # kind -> [n, top1, top5]
        nll, files_used = 0.0, 0
        for src in files:
            kinds = char_kinds(src)
            assert kinds is not None
            text = lm.file_start + src
            shift = len(lm.file_start)
            ids, offs = offsets(lm, text)
            top, lp = lm.windows(ids)
            for t in range(1, len(ids)):
                a, b = offs[t]
                a = a if a >= 0 else b - 1                    # the second half of a split character
                if a < shift:
                    continue
                kind = token_kind(src, kinds, a - shift, b - shift)
                row = hits[kind]
                row[0] += 1
                row[1] += int(top[t - 1, 0] == ids[t])
                row[2] += int((top[t - 1] == ids[t]).any())
                hits["all"][0] += 1
                hits["all"][1] += int(top[t - 1, 0] == ids[t])
                hits["all"][2] += int((top[t - 1] == ids[t]).any())
                nll -= float(lp[t - 1])
            files_used += 1
        n = hits["all"][0]
        out[lm.name] = {"files": files_used, "tokens": n, "chars": chars,
                        "nll_per_token": nll / n, "bits_per_char": nll / math.log(2) / chars,
                        "by_kind": {k: {"n": v[0], "top1": v[1] / v[0], "top5": v[2] / v[0]}
                                    for k, v in sorted(hits.items()) if v[0]}}
    return out


def _line_cuts(files: list[str], count: int, rng: random.Random) -> list[tuple[int, int, str]]:
    """(file, cut, target line): the cut is just before the newline that ends the line above, so the model
    writes the newline, the indentation and the line."""
    cands = []
    for f, src in enumerate(files):
        pos = 0
        lines = src.split("\n")
        for i, line in enumerate(lines):
            if i >= 3 and line.strip() and len(line) <= 160:
                cands.append((f, pos - 1, line))
            pos += len(line) + 1
    return rng.sample(cands, min(count, len(cands)))


def probe_next_line(lms: list[LM], probe: Probe, count: int, rng: random.Random, context: int = 256) -> dict:
    cuts = _line_cuts(probe.files, count, rng)
    out = {}
    stop = stopper(["\n"])
    for lm in lms:
        exact, sim, exact_strip = 0, 0.0, 0
        for f, cut, target in cuts:
            piece = probe.prefix(f, cut, context)
            gen = lm.generate(Probe.prompt(lm, probe.files[f], piece), 48, stop=_second_newline, seed=0)[0]
            pred = gen[1:] if gen.startswith("\n") else ""
            pred = pred[:stop(pred)] if stop(pred) is not None else pred
            exact += pred == target
            exact_strip += pred.strip() == target.strip()
            sim += edit_similarity(pred, target)
        out[lm.name] = {"lines": len(cuts), "exact": exact / len(cuts), "exact_ignoring_whitespace": exact_strip / len(cuts),
                        "edit_similarity": sim / len(cuts)}
    return out


def _second_newline(text: str) -> int | None:
    i = text.find("\n", 1)
    return i if i >= 0 else None


def _defs(files: list[str]) -> list[tuple[int, int, int, str]]:
    """(file, cut, def column, head): every function head (methods too) whose body is on the next lines."""
    out = []
    for f, src in enumerate(files):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tree = ast.parse(src)
        except (SyntaxError, ValueError, RecursionError):
            continue
        starts = [0]
        for line in src.splitlines(keepends=True):
            starts.append(starts[-1] + len(line))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.body:
                first = node.body[0].lineno
                if first <= node.lineno or first - 1 > len(starts) - 1:
                    continue
                cut = starts[first - 1] - 1                          # the newline before the body's first line
                head = src[starts[node.lineno - 1]:cut]
                if head.rstrip().endswith(":") and src[cut] == "\n":
                    out.append((f, cut, node.col_offset, head))
    return out


def probe_indent(lms: list[LM], probe: Probe, count: int, rng: random.Random, context: int = 256) -> dict:
    """After a `def ...:` line (cut before its newline), does the model start a line indented deeper than the def?"""
    cases = rng.sample(_defs(probe.files), count)
    out = {}
    for lm in lms:
        ok = 0
        for f, cut, col, _ in cases:
            piece = probe.prefix(f, cut, context)
            gen = lm.generate(Probe.prompt(lm, probe.files[f], piece), 12, stop=_second_newline, seed=0)[0]
            m = re.match(r"\n([ \t]*)\S", gen)
            ok += bool(m) and len(m.group(1).expandtabs(4)) > col
        out[lm.name] = {"cases": len(cases), "indents": ok / len(cases)}
    return out


def _open_cuts(probe: Probe, rng: random.Random, count: int, want: str) -> list[tuple[int, int, Lexer]]:
    """Cut points at reference-token boundaries inside an open bracket (want='bracket', not in a string) or
    inside an open short string (want='string')."""
    cands = []
    for f, src in enumerate(probe.files):
        _, offs = offsets(probe.ref, src)
        starts = sorted({a for a, _ in offs[8:] if a > 0})
        lex, j, states = Lexer(), 0, []
        for i, ch in enumerate(src):
            while j < len(starts) and starts[j] == i:
                ok = (want == "bracket" and lex.stack and lex.quote is None and not lex.comment and not lex.pending) or \
                     (want == "string" and lex.in_short_string and not lex.escape)
                if ok:
                    states.append((f, i, lex.copy()))
                j += 1
            lex.feed(ch)
        cands.extend(rng.sample(states, min(len(states), 4)))
    return rng.sample(cands, min(count, len(cands)))


def probe_brackets(lms: list[LM], probe: Probe, count: int, rng: random.Random, context: int = 256, new: int = 64) -> dict:
    br = _open_cuts(probe, rng, count, "bracket")
    st = _open_cuts(probe, rng, count // 2, "string")
    out = {}
    for lm in lms:
        all_c = inner_c = mism = s_ok = 0
        for f, cut, state in br:
            piece = probe.prefix(f, cut, context)
            gen = lm.generate(Probe.prompt(lm, probe.files[f], piece), new, seed=0)[0]
            r = brackets_closed(state, gen)
            all_c += r["all"]
            inner_c += r["inner"]
            mism += r["mismatch"]
        for f, cut, state in st:
            piece = probe.prefix(f, cut, context)
            gen = lm.generate(Probe.prompt(lm, probe.files[f], piece), new, seed=0)[0]
            s_ok += string_closed(state, gen)
        out[lm.name] = {"bracket_cases": len(br), "all_brackets_closed": all_c / len(br), "innermost_closed": inner_c / len(br),
                        "mismatched_closer": mism / len(br), "string_cases": len(st), "string_closed": s_ok / len(st),
                        "new_tokens": new}
    return out


def probe_parse(lms: list[LM], val_txt: Path, heads: int = 200) -> dict:
    """`ast.parse` validity of the function written after each of `heads` top-level def lines (evaluate.prompts):
    greedy, 96 new tokens, the head given alone like evaluate.py does."""
    hs = prompts(val_txt, heads)
    out = {}
    for lm in lms:
        ok = 0
        for h in hs:
            gen = lm.generate(lm.encode(lm.file_start + h), 96, seed=0)[0]
            ok += parses(body_of(h, gen))
        out[lm.name] = {"heads": len(hs), "parse_rate_greedy": ok / len(hs)}
    return out


def recheck_syntax_validity(tiny, tok, val_txt: Path, dev: str) -> dict:
    """evaluate.syntax_validity exactly as `tinypy eval` runs it (T=0.6, top-k 40, 96 tokens, seed 0)."""
    from .evaluate import syntax_validity
    v, _ = syntax_validity(tiny.model, tok, prompts(val_txt, 200), dev)
    return {"heads": 200, "syntax_valid": v, "temperature": 0.6, "top_k": 40, "max_new": 96, "seed": 0}


def _identifiers(files: list[str]) -> list[tuple[int, int, str, bool]]:
    """(file, start, name, seen before in this file) for every identifier token of every file that tokenizes."""
    out = []
    for f, src in enumerate(files):
        starts = [0]
        for line in src.splitlines(keepends=True):
            starts.append(starts[-1] + len(line))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
        except (tokenize.TokenError, SyntaxError, IndentationError):
            continue
        seen: set[str] = set()
        for tk in toks:
            if tk.type == tokenize.NAME and not keyword.iskeyword(tk.string) and len(tk.string) >= 2:
                a = starts[tk.start[0] - 1] + tk.start[1]
                if a > 0:
                    out.append((f, a, tk.string, tk.string in seen))
                seen.add(tk.string)
    return out


def probe_identifiers(lms: list[LM], probe: Probe, repeats: int, firsts: int, rng: random.Random, context: int = 448) -> dict:
    """Where an identifier starts, is it among the model's top 5 next tokens? The cut goes before the space that
    precedes it (byte-level tokenizers fold that space into the word); a candidate token counts when its text is
    what follows the cut and covers at least the first character of the name. Also: does greedy decoding write
    the whole name. Names seen earlier in the file and first occurrences are counted apart."""
    ids = _identifiers(probe.files)
    rep = rng.sample([x for x in ids if x[3]], repeats)
    first = rng.sample([x for x in ids if not x[3]], firsts)
    out = {}
    for lm in lms:
        res = {}
        for label, cases in (("repeated", rep), ("first_occurrence", first)):
            h1 = h5 = greedy = 0
            for f, a, name, _ in cases:
                src = probe.files[f]
                cut = a - 1 if src[a - 1] == " " else a
                lead = src[cut:a]
                follow = src[cut:cut + len(lead) + len(name) + 16]
                piece = probe.prefix(f, cut, context)
                p = Probe.prompt(lm, src, piece)
                top = lm.next_logits(p).topk(5).indices.tolist()
                good = [_covers(lm.decode([t]), follow, len(lead)) for t in top]
                h1 += good[0]
                h5 += any(good)
                g = lm.generate(p, 8, seed=0)[0]
                whole = lead + name
                greedy += g.startswith(whole) and (len(g) == len(whole) or not (g[len(whole)].isalnum() or g[len(whole)] == "_"))
            res[label] = {"cases": len(cases), "top1": h1 / len(cases), "top5": h5 / len(cases), "greedy_whole_name": greedy / len(cases)}
        out[lm.name] = res
    return out


def _covers(piece: str, follow: str, lead: int) -> bool:
    return len(piece) > lead and follow.startswith(piece)


# ------------------------------------------------------------------------------------------------ cost

def cost(lm: LM, prompt_ids: list[int], new: int = 128, repeats: int = 3) -> dict:
    """Batch 1. Prefill: the time to the first new token after a prompt. Decode: tokens/s over `new` tokens with
    the cache, and without it (re-reading the whole context each step, like GPT.generate)."""
    dev = lm.device

    def sync() -> None:
        if dev == "mps":
            torch.mps.synchronize()

    x = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    with torch.no_grad():
        for _ in range(2):                                     # warm-up
            lm._forward(x, None, 0)
            sync()
        first, cached, uncached = [], [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            logits, past = lm._forward(x, None, 0)
            int(logits[0, -1].argmax())
            first.append(time.perf_counter() - t0)
            pos = len(prompt_ids)
            t0 = time.perf_counter()
            for _ in range(new):
                nxt = logits[:, -1].argmax(-1, keepdim=True)
                logits, past = lm._forward(nxt, past, pos)
                pos += 1
            int(logits[0, -1].argmax())
            cached.append(new / (time.perf_counter() - t0))
            seq = x
            t0 = time.perf_counter()
            for _ in range(new):
                logits, _ = lm._forward(seq[:, -lm.context:], None, 0)
                seq = torch.cat([seq, logits[:, -1].argmax(-1, keepdim=True)], dim=1)
            int(seq[0, -1])
            uncached.append(new / (time.perf_counter() - t0))
    return {"device": dev, "prompt_tokens": len(prompt_ids), "new_tokens": new, "repeats": repeats,
            "first_token_ms": round(1000 * min(first), 2), "tokens_per_s_cached": round(max(cached), 1),
            "tokens_per_s_uncached": round(max(uncached), 1)}


def peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1 << 20) if sys.platform == "darwin" else r / 1024, 1)     # bytes on macOS, KiB on Linux


# ------------------------------------------------------------------------------------------- contamination

def _solution(t: dict) -> tuple[str, str]:
    """(function name, solution code) of a task: HumanEval's name is the last def of the prompt and its solution
    the canonical body; MBPP's name is the last def of the reference code, which is its own solution."""
    if "canonical" in t:
        return re.findall(r"def\s+(\w+)\s*\(", t["prompt"])[-1], t["canonical"][len(t["prompt"]):]
    names = re.findall(r"def\s+(\w+)\s*\(", t["canonical_code"]) or [""]
    return names[-1], t["canonical_code"]


def contamination(train_txt: Path, bench_data: Path, min_chars: int = 20) -> dict:
    """How much of HumanEval / MBPP the training text already holds: function names defined there with `def`,
    and solution lines (stripped, at least `min_chars` long) found verbatim as training lines."""
    text = train_txt.read_text(encoding="utf-8", errors="replace")
    lines = {ln.strip() for ln in text.splitlines()}
    defs = set(re.findall(r"^\s*def\s+(\w+)\s*\(", text, flags=re.M))
    out: dict = {"train_chars": len(text), "min_line_chars": min_chars}
    for name in ("humaneval", "mbpp"):
        items = tasks(name, bench_data)
        hit_names, total, found, heavy = [], 0, 0, []
        for t in items:
            fn, code = _solution(t)
            if fn in defs:
                hit_names.append(fn)
            ls = [ln.strip() for ln in code.splitlines() if len(ln.strip()) >= min_chars]
            h = sum(ln in lines for ln in ls)
            total, found = total + len(ls), found + h
            if ls and 2 * h >= len(ls):
                heavy.append(t["id"])
        out[name] = {"problems": len(items), "function_name_defined_in_train": len(hit_names),
                     "names": sorted(set(hit_names)), "solution_lines": total, "solution_lines_found_verbatim": found,
                     "problems_with_half_or_more_solution_lines_in_train": heavy}
    return out


# ------------------------------------------------------------------------------------------------ setup

def machine() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(), "torch": torch.__version__,
            "mps": torch.backends.mps.is_available(), "cpus": os.cpu_count()}
    if sys.platform == "darwin":
        for key, name in (("machdep.cpu.brand_string", "cpu"), ("hw.memsize", "memory_bytes")):
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                info[name] = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5).stdout.strip()
    return info


def dataset_revisions(bench_data: Path) -> dict:
    out = {}
    for sub in sorted(bench_data.iterdir()) if bench_data.is_dir() else []:
        meta = sub / "hfpub.json"
        if meta.is_file():
            m = json.loads(meta.read_text())
            out[sub.name] = {k: m.get(k) for k in ("repo", "type", "sha", "license")}
    return out


def write_part(raw: Path, section: str, model: str, result: dict, earlier: str | None = None) -> Path:
    path = raw / "parts" / f"{section}-{_slug(model)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    command = " ".join(["tinypy", *sys.argv[1:]])
    data = {"section": section, "model": model, "command": f"{earlier} ; then {command}" if earlier else command,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "result": result}
    path.write_text(json.dumps(data, indent=1) + "\n")
    return path


def repeats_a_line(completion: str, times: int = 3) -> bool:
    """True when one line with a letter or digit in it (stripped) occurs `times` or more times: the model is
    looping. Lines of only quotes or brackets (docstring delimiters, closers) repeat in normal code."""
    counts = Counter(line.strip() for line in completion.splitlines() if re.search(r"\w", line))
    return bool(counts) and max(counts.values()) >= times


def degeneration(raw: Path, task: str, model: str) -> dict | None:
    """How many greedy completions loop on one line, from the raw outputs of `run_tasks`."""
    path = raw / f"{task}-{_slug(model)}.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    looping = sum(repeats_a_line(r["greedy"]) for r in rows)
    return {"problems": len(rows), "greedy_repeats_a_line_3x": looping / len(rows)}


def report(raw: Path, out: Path, extra: dict) -> dict:
    """Merge every part into one file: {section: {model: result}}, plus the commands that made them, plus
    the share of greedy task completions that loop on one line."""
    merged: dict = dict(extra)
    commands: dict[str, str] = {}
    for p in sorted((raw / "parts").glob("*.json")):
        d = json.loads(p.read_text())
        merged.setdefault(d["section"], {})[d["model"]] = d["result"]
        commands[f"{d['section']}/{d['model']}"] = d["command"]
        if d["section"] in ("humaneval", "mbpp"):
            deg = degeneration(raw, d["section"], d["model"])
            if deg is not None:
                merged.setdefault("degeneration", {}).setdefault(d["section"], {})[d["model"]] = deg
    merged["commands"] = commands
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(merged, indent=1) + "\n")
    return merged


# ------------------------------------------------------------------------------------------------- runner

SECTIONS = ("sandbox", "humaneval", "mbpp", "probes", "cost", "contam", "report")


def add_arguments(p) -> None:
    p.add_argument("section", choices=[*SECTIONS, "cost-one"])
    p.add_argument("--models", default="tiny,codeparrot,ngram", help="comma-separated: tiny, codeparrot, ngram")
    p.add_argument("--device", default="cpu", help="cpu or mps (cost always measures both)")
    p.add_argument("--data", default="data/py2")
    p.add_argument("--ckpt", default=str(Path.home() / "DevBox/Research/tiny-python-llm-hf-small-v3/up/ckpt.pt"))
    p.add_argument("--bench-data", default="bench-data")
    p.add_argument("--raw", default="bench-raw")
    p.add_argument("--out", default="bench-results/14m.json")
    p.add_argument("--limit", type=int, help="first N problems only (a smoke test)")
    p.add_argument("--samples", type=int, default=20)
    p.add_argument("--scale", type=float, default=1.0, help="probe sizes times this (a smoke test)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--only", help="probes: comma-separated probe names to redo, merged into the existing part")


def load(name: str, a, dev: str) -> LM:
    from .lm import GPT2LM, NGramLM, TinyLM
    d = Path(a.data)
    if name == "tiny":
        return TinyLM(Path(a.ckpt), d / "tokenizer.json", dev)
    if name == "codeparrot":
        return GPT2LM(Path(a.bench_data) / "codeparrot-small", dev)
    if name == "ngram":
        return NGramLM(d / "train.bin", d / "tokenizer.json")
    raise ValueError(f"unknown model {name!r}")


def main(a) -> int:
    raw, bench_data, d = Path(a.raw), Path(a.bench_data), Path(a.data)
    names = [m for m in a.models.split(",") if m]
    say = lambda m: print(m, flush=True)                          # noqa: E731
    if a.section == "sandbox":
        for task in ("humaneval", "mbpp"):
            r = check_canonical(task, bench_data)
            write_part(raw, "sandbox", task, r)
            say(f"{task}: canonical {r['canonical_passed']}/{r['problems']} {r['canonical_failed'][:5]}")
        return 0
    if a.section == "contam":
        write_part(raw, "contamination", "train", contamination(d / "train.txt", bench_data))
        return 0
    if a.section == "report":
        extra = {"machine": machine(), "datasets": dataset_revisions(bench_data), "seed": a.seed,
                 "checkpoint": _file_info(Path(a.ckpt)), "train_bin_tokens": (d / "train.bin").stat().st_size // 2}
        report(raw, Path(a.out), extra)
        say(f"wrote {a.out}")
        return 0
    if a.section in ("cost", "cost-one"):
        return _cost(a, names)
    for name in names:
        t0 = time.time()
        lm = load(name, a, a.device if name != "ngram" else "cpu")
        say(f"{lm.name} loaded in {time.time() - t0:.0f}s")
        if a.section in ("humaneval", "mbpp"):
            r = run_tasks(lm, a.section, bench_data, raw, n=a.samples, seed=a.seed, limit=a.limit,
                          sample=name != "ngram", log=say)
            write_part(raw, a.section, lm.name, r)
            say(json.dumps({k: v for k, v in r.items() if not isinstance(v, list)}))
        else:
            r = run_probes(lm, a, say)
            if a.only:                                            # redo some probes, keep the others
                prev = raw / "parts" / f"probes-{_slug(lm.name)}.json"
                old_part = json.loads(prev.read_text())
                r = {**old_part["result"], **r}
                write_part(raw, "probes", lm.name, r, earlier=old_part["command"])
            else:
                write_part(raw, "probes", lm.name, r)
    return 0


def run_probes(lm: LM, a, say: Callable[[str], None]) -> dict:
    """All probes for one model. The cut points depend only on the seed and the tiny tokenizer, so every model
    sees the same characters."""
    from .lm import TinyLM
    d = Path(a.data)
    files = val_files(d / "val.txt")
    ref = lm if isinstance(lm, TinyLM) else _RefTokens(d / "tokenizer.json")
    probe = Probe(files, ref)
    size = lambda n: max(1, int(n * a.scale))                     # noqa: E731
    out: dict = {}
    steps = [
        ("next_token", lambda: probe_next_token([lm], files, size(100_000), ref)),
        ("next_line", lambda: probe_next_line([lm], probe, size(1000), random.Random(a.seed))),
        ("indent_after_def", lambda: probe_indent([lm], probe, size(500), random.Random(a.seed + 1))),
        ("brackets_quotes", lambda: probe_brackets([lm], probe, size(500), random.Random(a.seed + 2))),
        ("parse_greedy", lambda: probe_parse([lm], d / "val.txt", size(200))),
        ("identifiers", lambda: probe_identifiers([lm], probe, size(1000), size(500), random.Random(a.seed + 3))),
    ]
    only = set(a.only.split(",")) if getattr(a, "only", None) else None
    for key, job in steps:
        if only is not None and key not in only:
            continue
        t0 = time.time()
        out[key] = job()[lm.name]
        out[key]["seconds"] = round(time.time() - t0, 1)
        say(f"{lm.name} {key}: {json.dumps(out[key])[:300]}")
    if isinstance(lm, TinyLM) and (only is None or "syntax_validity_recheck" in only):
        from .tok import load as load_tok
        out["syntax_validity_recheck"] = recheck_syntax_validity(lm, load_tok(d / "tokenizer.json"), d / "val.txt", lm.device)
        say(f"recheck: {out['syntax_validity_recheck']}")
    return out


class _RefTokens(LM):
    """Only the tiny tokenizer, for choosing cut points when the tiny model itself is not loaded."""

    def __init__(self, tokenizer: Path) -> None:
        from tokenizers import Tokenizer
        self.tok, self.name, self.context, self.eos = Tokenizer.from_file(str(tokenizer)), "tiny-tokenizer", 512, None
        self.file_start = END + "\n"


def _file_info(path: Path) -> dict:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return {"path": path.name, "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def _cost(a, names: list[str]) -> int:
    """`cost` starts one child per (model, device) so each peak-memory figure is that model's alone;
    `cost-one` is the child."""
    if a.section == "cost-one":
        name = names[0]
        t0 = time.time()
        lm = load(name, a, a.device)
        r: dict = {"load_seconds": round(time.time() - t0, 2)}
        files = val_files(Path(a.data) / "val.txt")
        ids = lm.encode(lm.file_start + "\n".join(files[:3]))[:256]
        if name == "ngram":
            t0 = time.perf_counter()
            lm.generate(ids, 64, seed=0)
            r.update(device="cpu", tokens_per_s_cached=round(64 / (time.perf_counter() - t0), 1), train_tokens=lm.train_tokens,
                     table_bytes=sum(u.numel() * 8 + c.numel() * 8 for u, c in lm.tables.values()))
        else:
            r.update(cost(lm, ids))
            params = lm.model.parameters_count() if name == "tiny" else lm.parameters_count()
            r.update(parameters=params, weights_fp32_bytes=params * 4)
        r["peak_rss_mb"] = peak_rss_mb()
        print("RESULT " + json.dumps(r), flush=True)
        return 0
    for name in names:
        devices = ["cpu"] if name == "ngram" else ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]
        res = {}
        for dev in devices:
            cmd = [sys.executable, "-m", "tinypy.cli", "bench", "cost-one", "--models", name, "--device", dev,
                   "--data", a.data, "--ckpt", a.ckpt, "--bench-data", a.bench_data]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
            res[dev] = json.loads(line[-1][7:]) if line else {"error": p.stderr.strip().splitlines()[-1:]}
            print(name, dev, res[dev], flush=True)
        write_part(Path(a.raw), "cost", name, res)
    return 0
