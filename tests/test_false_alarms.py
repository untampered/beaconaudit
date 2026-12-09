"""Paper, Section III-A ('Why false alarms stay rare', 'Independence matters'): the test keeps its false-alarm
rate when answers are drawn independently, and can lose it when all questions share one split of the answers."""
import numpy as np

from beaconaudit.features import Features
from beaconaudit.probe import load_bank
from beaconaudit.stats import Sample, compare

W = load_bank().weights


def _session(bits_per_question):
    """12 questions, 3 X and 3 Y answers each; answer j of a question is one of two answers, chosen by bit j."""
    X, Y = [], []
    for i, bits in enumerate(bits_per_question):
        for j, b in enumerate(bits):
            f = Features([1.0, 0.0] if b else [0.0, 1.0], [], [], None, 0.0, 10)
            (X if j < 3 else Y).append(Sample(f"q{i}", "news", "public", "s", "s", f))
    return X, Y


def test_shared_split_across_questions_breaks_the_guarantee():
    """Six fair coin flips, made once per session, decide answers 1 to 6 of all 12 questions. The answers to each
    question are exchangeable, but with probability 2/64 the shared split matches the labels and X and Y differ on
    every question at once. All 64 equally likely outcomes, exactly."""
    p = [compare("t", *_session([[(code >> j) & 1 for j in range(6)]] * 12), W, 999, code).p for code in range(64)]
    assert p[0b000111] == p[0b111000] == 1 / 1000
    assert sum(x <= 0.01 for x in p) == 14             # 14 of 64 outcomes flagged at the 1 % level


def test_independent_draws_keep_the_level():
    """The same answers with fresh coin flips per question: P[p <= 0.01] <= 0.01."""
    rng = np.random.default_rng(7)
    hits = sum(compare("t", *_session(rng.integers(0, 2, (12, 6))), W, 199, s).p <= 0.01 for s in range(300))
    assert hits <= 9          # expected at most 3 of 300; 10 or more has probability below 0.1 %
