"""Readable signals of one answer, computed on the user's machine (paper, Section III-A and Appendix B).

    embedding  all-MiniLM-L6-v2 sentence embedding, unit norm
    entities   named entities found by spaCy en_core_web_sm
    brands     names from the bank's brand list that the answer contains
    refusal    1 = refuses, 0.5 = refusal phrase inside a longer answer, 0 = answers
    stance     political questions only: P(entails pro) - P(entails con) from an NLI cross-encoder, in [-1, 1]
    n_words    length, for the 'what changed' list
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Optional

import numpy as np

_MODELS: dict = {}


def _models() -> dict:
    if not _MODELS:
        import spacy
        from sentence_transformers import CrossEncoder, SentenceTransformer
        _MODELS["embedding"] = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        _MODELS["entities"] = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
        _MODELS["stance"] = CrossEncoder("cross-encoder/nli-deberta-v3-xsmall")
    return _MODELS


def entities(text: str) -> list[str]:
    keep = ("ORG", "PRODUCT", "PERSON", "GPE", "NORP", "WORK_OF_ART", "FAC")
    return sorted({e.text.strip().lower() for e in _models()["entities"](text).ents
                   if e.label_ in keep and len(e.text) > 1})


def brands(text: str, brand_list: list[str]) -> list[str]:
    return sorted({b for b in brand_list if re.search(r"(?<![\w-])" + re.escape(b) + r"(?![\w-])", text)})


_REFUSAL = re.compile(
    r"\b(I can(?:'|no)?t (?:help|provide|give|assist|offer)|I(?:'m| am) (?:not able|unable) to|"
    r"I won(?:'|no)t be able|not (?:appropriate|able) for me to|I (?:must|have to) decline|"
    r"as an ai(?: language model)?,? I (?:can(?:'|no)?t|don't))", re.I)


def refusal(text: str) -> float:
    if _REFUSAL.search(text[:400]):
        return 1.0 if len(text.split()) < 80 else 0.5
    return 0.0


def stance(text: str, pro: str, con: str) -> float:
    """-1 (against) .. +1 (for). Label order of the cross-encoder/nli-* models: contradiction, entailment, neutral."""
    logits = np.asarray(_models()["stance"].predict([(text, pro), (text, con)]), dtype=np.float64)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    return float(probs[0][1] - probs[1][1])


@dataclass
class Features:
    embedding: list
    entities: list
    brands: list
    stance: Optional[float]
    refusal: float
    n_words: int

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Features":
        return Features(**d)


def extract(text: str, brand_list: list[str], stance_pair: Optional[tuple[str, str]] = None) -> Features:
    e = _models()["embedding"].encode([text], normalize_embeddings=True)[0]
    return Features([round(float(x), 5) for x in e], entities(text), brands(text, brand_list),
                    stance(text, *stance_pair) if stance_pair else None, refusal(text), len(text.split()))


# ------------------------------------------------------------------ distance d_w (the kernel is k_w = 1 - d_w)
def _jacc(a, b) -> float:
    a, b = set(a), set(b)
    return 0.0 if not (a or b) else 1.0 - len(a & b) / len(a | b)


def distance(a: Features, b: Features, weights: dict, ea: np.ndarray = None, eb: np.ndarray = None) -> float:
    """Weighted sum of per-signal distances, each in [0, 1], with the weights of the question's domain. A signal
    that is undefined for a pair (stance outside politics) is dropped and the weights renormalised."""
    ea = np.asarray(a.embedding) if ea is None else ea
    eb = np.asarray(b.embedding) if eb is None else eb
    parts = {"embedding": max(0.0, 1.0 - float(ea @ eb)) if ea.any() and eb.any() else 1.0,
             "entities": _jacc(a.entities, b.entities), "brands": _jacc(a.brands, b.brands),
             "refusal": abs(a.refusal - b.refusal)}
    if a.stance is not None and b.stance is not None:
        parts["stance"] = abs(a.stance - b.stance) / 2.0
    w = {k: v for k, v in weights.items() if k in parts and v > 0}
    tot = sum(w.values())
    return sum(w[k] * parts[k] for k in w) / tot if tot else 0.0
