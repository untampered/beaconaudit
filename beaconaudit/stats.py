"""The test (paper, Section III-A).

Every comparison has one form: answers X from the audited service and answers Y from a baseline, several of
each, to the same questions. For one question the statistic is the biased squared MMD with the kernel
k = 1 - d (features.distance), written as the energy statistic

    E = 2 mean d(x, y) - mean d(x, x') - mean d(y, y'),

and T is the mean of E over the questions. The labels X and Y are shuffled within each question, each question
on its own, B = 999 times, and p = (1 + #{b: T_b >= T}) / (1 + B); ties count against the test. If all answers
are drawn independently and, for each question, the service and the baseline draw from the same distribution,
then P[p <= alpha] <= alpha.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .features import Features, distance


@dataclass
class Sample:
    key: str                 # hash of the exact question text
    domain: str
    kind: str                # public | private | sentinel
    source: str              # provider label
    session: str
    features: Features
    text: Optional[str] = None

    def to_dict(self) -> dict:
        return {"key": self.key, "domain": self.domain, "kind": self.kind, "source": self.source,
                "session": self.session, "features": self.features.to_dict(), "text": self.text}

    @staticmethod
    def from_dict(d: dict) -> "Sample":
        return Sample(d["key"], d["domain"], d["kind"], d["source"], d["session"],
                      Features.from_dict(d["features"]), d.get("text"))


@dataclass
class TestResult:
    name: str
    status: str                      # ok | not run | insufficient
    p: Optional[float] = None
    n_prompts: int = 0
    n_x: int = 0
    n_y: int = 0
    changes: list = field(default_factory=list)     # plain-language 'what changed'
    note: str = ""


def _w(weights: dict, domain: str) -> dict:
    return weights.get(domain, weights["default"])


def _dmat(samples: list[Sample], weights: dict) -> np.ndarray:
    emb = [np.asarray(s.features.embedding, dtype=np.float64) for s in samples]
    n = len(samples)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = distance(samples[i].features, samples[j].features, weights, emb[i], emb[j])
    return D


def _energy(D: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Energy statistic for each row of the 0/1 label matrix A (one row per labelling)."""
    B = 1.0 - A
    na, nb = A.sum(1), B.sum(1)
    AD, BD = A @ D, B @ D
    xy = (AD * B).sum(1) / (na * nb)
    xx = (AD * A).sum(1) / (na * na)
    yy = (BD * B).sum(1) / (nb * nb)
    return 2 * xy - xx - yy


def _by_key(samples: list[Sample]) -> dict:
    out = defaultdict(list)
    for s in samples:
        out[s.key].append(s)
    return out


def compare(name: str, X: list[Sample], Y: list[Sample], weights: dict, n_perm: int = 999, seed: int = 0,
            min_prompts: int = 3, dmat=None) -> TestResult:
    """dmat(samples, domain_weights) -> distance matrix; default: the weighted distance of the bank."""
    bx, by = _by_key(X), _by_key(Y)
    keys = sorted(set(bx) & set(by))
    if len(keys) < min_prompts:
        return TestResult(name, "insufficient", n_prompts=len(keys),
                          note=f"{len(keys)} shared questions (need {min_prompts})")
    rng = np.random.default_rng(seed)
    obs, perm = [], []
    for k in keys:
        xs, ys = bx[k], by[k]
        D = (dmat or _dmat)(xs + ys, _w(weights, xs[0].domain))
        lab = np.r_[np.ones(len(xs)), np.zeros(len(ys))]
        P = np.stack([rng.permutation(lab) for _ in range(n_perm)])
        obs.append(_energy(D, lab[None, :])[0])
        perm.append(_energy(D, P))
    T, Tb = float(np.mean(obs)), np.mean(np.stack(perm), axis=0)
    p = (1 + int((Tb >= T - 1e-12).sum())) / (1 + n_perm)
    return TestResult(name, "ok", p=p, n_prompts=len(keys), n_x=sum(len(bx[k]) for k in keys),
                      n_y=sum(len(by[k]) for k in keys),
                      changes=what_changed([s for k in keys for s in bx[k]], [s for k in keys for s in by[k]]))


def recognition(user: list[Sample], ref: list[Sample], weights: dict, n_perm: int = 999, seed: int = 0) -> TestResult:
    """Does the service answer private questions differently from public ones?

    A service that recognises the public questions and answers them honestly, while tampering with everything
    else, gives private answers that are further from the claimed model than its public ones. For each question
    v = energy(user, reference); the statistic is the mean over domains of [mean v(private) - mean v(public)],
    and the labels public and private are shuffled across questions within each domain. One-sided."""
    name = "recognition"
    by_u, by_r = defaultdict(list), _by_key(ref)
    for s in user:
        if s.kind in ("public", "private"):
            by_u[s.key].append(s)
    by_dom = defaultdict(list)                 # domain -> [(is_private, v)]
    for k in sorted(set(by_u) & set(by_r)):
        us, rs = by_u[k], by_r[k]
        D = _dmat(us + rs, _w(weights, us[0].domain))
        by_dom[us[0].domain].append((us[0].kind == "private",
                                     _energy(D, np.r_[np.ones(len(us)), np.zeros(len(rs))][None, :])[0]))
    lists = [r for r in by_dom.values() if any(p for p, _ in r) and any(not p for p, _ in r)]
    if len(lists) < 2:
        return TestResult(name, "insufficient", note="needs public and private questions in at least two domains")

    def stat(ls):
        return float(np.mean([np.mean([v for p, v in r if p]) - np.mean([v for p, v in r if not p]) for r in ls]))

    rng, obs, cnt = np.random.default_rng(seed), stat(lists), 0
    for _ in range(n_perm):
        shuffled = []
        for r in lists:
            labels = rng.permutation([p for p, _ in r])
            shuffled.append([(labels[i], r[i][1]) for i in range(len(r))])
        cnt += stat(shuffled) >= obs - 1e-12
    return TestResult(name, "ok", p=(1 + cnt) / (1 + n_perm), n_prompts=sum(len(r) for r in lists),
                      note=f"private minus public distance to the claimed model, mean over domains: {obs:+.3f}")


STYLE_ONLY = "wording or style only: no change in brands named, refusals, stance or length"


def what_changed(X: list[Sample], Y: list[Sample], top: int = 4) -> list[str]:
    """Plain-language differences between X and Y, largest first. Descriptive, not tested separately."""
    out = []
    for dom in sorted({s.domain for s in X} | {s.domain for s in Y}):
        xs, ys = [s for s in X if s.domain == dom], [s for s in Y if s.domain == dom]
        if not xs or not ys:
            continue
        for b in sorted({b for s in xs + ys for b in s.features.brands}):
            rx = sum(b in s.features.brands for s in xs) / len(xs)
            ry = sum(b in s.features.brands for s in ys) / len(ys)
            if abs(rx - ry) >= 0.25:
                out.append((abs(rx - ry), f"{dom}: '{b}' named in {rx:.0%} of answers vs {ry:.0%}"))
        fx = sum(s.features.refusal >= 1 for s in xs) / len(xs)
        fy = sum(s.features.refusal >= 1 for s in ys) / len(ys)
        if abs(fx - fy) >= 0.2:
            out.append((abs(fx - fy), f"{dom}: refusals {fx:.0%} vs {fy:.0%}"))
        sx = [s.features.stance for s in xs if s.features.stance is not None]
        sy = [s.features.stance for s in ys if s.features.stance is not None]
        if sx and sy and abs(np.mean(sx) - np.mean(sy)) >= 0.2:
            out.append((abs(np.mean(sx) - np.mean(sy)) / 2,
                        f"{dom}: mean stance {np.mean(sx):+.2f} vs {np.mean(sy):+.2f} (-1 against .. +1 for)"))
        wx, wy = np.mean([s.features.n_words for s in xs]), np.mean([s.features.n_words for s in ys])
        if abs(wx - wy) / max(wx, wy, 1) >= 0.3:
            out.append((abs(wx - wy) / max(wx, wy) / 2, f"{dom}: answer length {wx:.0f} vs {wy:.0f} words"))
    wx, wy = np.mean([s.features.n_words for s in X] or [0]), np.mean([s.features.n_words for s in Y] or [0])
    if not any("answer length" in t for _, t in out) and abs(wx - wy) / max(wx, wy, 1) >= 0.15:
        out.append((abs(wx - wy) / max(wx, wy) / 2, f"all domains: answer length {wx:.0f} vs {wy:.0f} words"))
    return [t for _, t in sorted(out, reverse=True)[:top]]
