"""Tests for tinypy.bench: the sandbox, pass@k, token kinds, the bracket lexer, distances, offsets, the n-gram."""
from __future__ import annotations

import math
import struct
from pathlib import Path

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from tinypy import bench
from tinypy.data import END
from tinypy.lm import LM, NGramLM

# ------------------------------------------------------------------------------------------------ sandbox


def test_sandbox_runs_a_passing_program():
    assert bench.run_sandboxed("assert 1 + 1 == 2\n")["passed"]


def test_sandbox_reports_a_failing_assert():
    r = bench.run_sandboxed("assert 1 == 2\n")
    assert r["status"] == "failed" and "AssertionError" in r["detail"]


def test_sandbox_refuses_network():
    r = bench.run_sandboxed("import socket\nsocket.create_connection(('127.0.0.1', 80), timeout=1)\n")
    assert not r["passed"]
    r = bench.run_sandboxed("import socket\nsocket.socket()\n")
    assert not r["passed"]


def test_sandbox_refuses_new_processes():
    assert not bench.run_sandboxed("import os\nif os.fork() == 0:\n    os._exit(0)\n")["passed"]
    assert not bench.run_sandboxed("import subprocess\nsubprocess.run(['/bin/echo', 'x'], check=True)\n")["passed"]


def test_sandbox_times_out():
    assert bench.run_sandboxed("while True:\n    pass\n", timeout=1.5)["status"] == "timeout"


def test_sandbox_limits_memory():
    r = bench.run_sandboxed("x = bytearray(3 << 30)\nfor i in range(0, len(x), 4096):\n    x[i] = 1\n", mem=256 << 20)
    assert not r["passed"]


def test_sandbox_cannot_write_outside(tmp_path: Path):
    target = tmp_path / "escaped.txt"
    bench.run_sandboxed(f"open({str(target)!r}, 'w').write('x')\n")
    assert not target.exists()


def test_run_many_keeps_order_and_dedupes():
    res = bench.run_many(["assert True\n", "assert False\n", "assert True\n"], workers=2)
    assert [r["passed"] for r in res] == [True, False, True]


# ------------------------------------------------------------------------------------------------ pass@k


def test_pass_at_k():
    assert bench.pass_at_k(20, 0, 10) == 0.0
    assert bench.pass_at_k(20, 20, 1) == 1.0
    assert bench.pass_at_k(20, 1, 1) == pytest.approx(1 / 20)
    assert bench.pass_at_k(20, 1, 10) == pytest.approx(10 / 20)               # 1 - C(19,10)/C(20,10)
    assert bench.pass_at_k(5, 2, 2) == pytest.approx(1 - math.comb(3, 2) / math.comb(5, 2))
    assert bench.pass_at_k(20, 11, 10) == 1.0


def test_stopper_cuts_at_the_first_stop():
    cut = bench.stopper(["\ndef", "\nclass"])
    assert cut("    return 1\nclass A:\ndef f") == len("    return 1")
    assert cut("    return 1") is None


# ------------------------------------------------------------------------------------------------ kinds


def test_char_kinds_and_token_kind():
    src = "def f(x):\n    return x + 1  # one\n"
    kinds = bench.char_kinds(src)
    assert kinds is not None
    kind = lambda s: bench.token_kind(src, kinds, src.index(s), src.index(s) + len(s))   # noqa: E731
    assert kind("def") == "keyword"
    assert kind(" f") == "identifier"
    assert kind("(") == "operator"
    assert kind("1") == "number"
    assert kind("# one") == "string_comment"
    assert kind("\n    ") == "whitespace"


def test_char_kinds_rejects_broken_source():
    assert bench.char_kinds("def f(:\n    '''never closed\n") is None


# ------------------------------------------------------------------------------------------------ lexer


def lex(s: str) -> bench.Lexer:
    lx = bench.Lexer()
    for ch in s:
        lx.feed(ch)
    return lx


def test_lexer_tracks_brackets_strings_and_comments():
    assert lex("f(a, [b").stack == ["(", "["]
    assert lex("f('(', \"[\"").stack == ["("]                 # brackets inside strings do not count
    assert lex("x = 1  # (\n").stack == []
    assert lex('s = "a\\"b').in_short_string                  # an escaped quote does not close
    assert not lex("s = ''").in_short_string                  # an empty string is closed
    t = lex('s = """a\n(')
    assert t.quote == '"""' and t.stack == []


def test_brackets_closed():
    state = lex("f(a, [b")
    assert bench.brackets_closed(state, "])\n")["all"]
    r = bench.brackets_closed(state, "]\n")
    assert not r["all"] and r["inner"]
    assert bench.brackets_closed(state, ")\n")["mismatch"]
    assert bench.brackets_closed(state, "']' ])")["all"]       # a ] inside a string is not a closer


def test_string_closed():
    state = lex('print("hel')
    assert bench.string_closed(state, 'lo")\n')
    assert not bench.string_closed(state, "lo\n")
    assert bench.string_closed(lex("x = '''a\n"), "b\nc'''\n")


# ------------------------------------------------------------------------------------------------ distance


def test_levenshtein_and_similarity():
    assert bench.levenshtein("kitten", "sitting") == 3
    assert bench.levenshtein("", "abc") == 3
    assert bench.edit_similarity("abc", "abc") == 1.0
    assert bench.edit_similarity("", "") == 1.0
    assert bench.edit_similarity("abcd", "abce") == pytest.approx(0.75)


# ------------------------------------------------------------------------------------------- offsets, n-gram


@pytest.fixture(scope="module")
def byte_tok(tmp_path_factory) -> Path:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    text = ["def f(x):\n    return x + 1\n", "def g(y):\n    return y * 2  # é 世界\n"] * 50
    tok.train_from_iterator(text, trainers.BpeTrainer(vocab_size=300, special_tokens=[END],
                                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    path = tmp_path_factory.mktemp("tok") / "tokenizer.json"
    tok.save(str(path))
    return path


class _TokOnly(LM):
    def __init__(self, path: Path) -> None:
        self.tok, self.name, self.context, self.eos = Tokenizer.from_file(str(path)), "t", 64, None


def test_offsets_cover_the_text_with_leading_spaces(byte_tok: Path):
    lm = _TokOnly(byte_tok)
    text = END + "\ndef g(y):\n    return y  # é 世界\n"
    ids, spans = bench.offsets(lm, text)
    assert len(ids) == len(spans)
    assert spans[0] == (0, len(END))
    starts = [a for a, _ in spans if a >= 0]
    assert starts == sorted(starts) and starts[0] == 0
    joined = "".join(text[a:b] for a, b in spans if a >= 0)
    assert joined == text                                     # mid-character tokens only lose a duplicate
    for (a, _b), t in zip(spans, ids, strict=True):
        piece = lm.tok.id_to_token(t)
        if a >= 0 and piece.startswith("\u0120"):              # Ġ: a token that carries its leading space
            assert text[a] == " "


def test_ngram_counts_and_backoff(tmp_path: Path, byte_tok: Path):
    tok = Tokenizer.from_file(str(byte_tok))
    ids = tok.encode("def f(x):\n    return x + 1\n" * 20).ids
    (tmp_path / "train.bin").write_bytes(struct.pack(f"<{len(ids)}H", *ids))
    ng = NGramLM(tmp_path / "train.bin", byte_tok, n=3)
    assert ng.train_tokens == len(ids)
    p = ng.scores(ids[:2])
    assert float(p.sum()) == pytest.approx(1.0)
    assert int(p.argmax()) == ids[2]                          # a seen trigram is the top prediction
    top, lp = ng.windows(ids[:30])
    assert top.shape == (29, 5) and bool((lp <= 0).all())
    assert ng.generate(ids[:5], 6)[0] == tok.decode(ids[5:11])


def test_next_token_files_skips_broken_files_and_stops_at_budget(byte_tok: Path):
    lm = _TokOnly(byte_tok)
    lm.file_start = END + "\n"
    files = ["def f(x):\n    return x\n", "def f(:\n    '''open\n", "x = 1\n", "y = 2\n"]
    chosen = bench.next_token_files(lm, files, budget=1)
    assert chosen == [files[0]]
    assert bench.next_token_files(lm, files, budget=10_000) == [files[0], files[2], files[3]]


def test_repeats_a_line():
    assert bench.repeats_a_line("    if y:\n        return y\n" * 3)
    assert not bench.repeats_a_line("    return len(string)\n\n")
    assert not bench.repeats_a_line("")
    assert not bench.repeats_a_line('    """\n    doc\n    """\n' * 2)            # docstring delimiters are not a loop
