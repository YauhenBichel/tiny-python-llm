"""The tiny intent classifiers learn a toy version of the task from scratch, on the CPU, in a second or two."""
from __future__ import annotations

from tinypy import intent

BUG = ["the totals come out one too low", "fix the crash in the report writer", "last_price raises IndexError on an empty list",
       "the parser returns the wrong value for negative numbers", "there is a bug in the date handling", "it fails with a KeyError"]
TEST = ["write a unit test for apply_discount", "add tests for the parser", "cover slugify with a test", "write pytest cases for the loader",
        "test the edge cases of average", "add a test that checks empty input"]
ASK = ["what does compute_total return?", "how does the cache work?", "where is the config read?", "what does this function do?",
       "why is retry called twice?", "explain the loader module"]


def rows(texts: list[str], label: str, times: int) -> list[tuple[str, str]]:
    return [(t, label) for t in texts] * times


def test_both_models_learn_three_intents_from_scratch() -> None:
    train = rows(BUG[:4], "bugfix", 6) + rows(TEST[:4], "write_tests", 6) + rows(ASK[:4], "question", 6)
    held_out = rows(BUG[4:], "bugfix", 1) + rows(TEST[4:], "write_tests", 1) + rows(ASK[4:], "question", 1) + [("anything", "unknown_label")]
    for kind in ("bag", "transformer"):
        got = intent.fit(kind, train, {"train": train, "held_out": held_out}, vocab_size=300, width=32, epochs=30)
        # Twelve sentences cannot show how well it generalises: that is measured on py-harness's real data, not here.
        assert got["train"] == 1.0 and got["held_out_n"] == 6          # it fits what it saw; the unknown label is not scored
        assert got["parameters"] < 100_000
        again = intent.fit(kind, train, {"held_out": held_out}, vocab_size=300, width=32, epochs=30)
        assert again["held_out"] == got["held_out"]                    # the same seed gives the same model
