"""Optional: move private and sentinel questions out of the public bank.

A provider can list every string the bank can produce and answer those honestly. A model of the user's choice
(ideally one that runs locally) rewrites each private and sentinel question in a style chosen by the user's
secret. A rewrite must keep the slot values; if three attempts fail, the bank text is used. Public questions
are never rewritten: they must stay identical across users. Sentinel rewrites are cached, so the same
questions are asked in every session.
"""
from __future__ import annotations

import hashlib
import re
from typing import Callable, Optional

from .probe import Probe

STYLES = ["casual and short, lower case, as typed on a phone", "polite and a bit wordy",
          "terse, like a search query turned into a question", "with one small typo, informal",
          "adds a short reason for asking, without personal details", "direct, one sentence"]

PROMPT = ("Rewrite the question below the way a real person might type it into a chat assistant. Style: {style}. "
          "Keep its meaning and every specific detail ({details}). Do not answer it, do not add personal details "
          "about the asker. Output only the rewritten question.\n\nQuestion: {q}")


def keeps_details(text: str, slots: dict) -> bool:
    low = text.lower()
    for v in slots.values():
        words = [w for w in re.findall(r"[a-z0-9-]+", v.lower()) if len(w) > 3]
        if words and sum(w[:5] in low for w in words) < max(1, len(words) // 2):
            return False
    return 10 < len(text) < 500


def model_rewriter(provider) -> Callable[[Probe, bytes], str]:
    def rw(p: Probe, secret: bytes) -> str:
        s0 = hashlib.sha256(secret + b"|style|" + p.bank_text.encode()).digest()[0] % len(STYLES)
        for i in range(3):                  # a rewrite that drops a detail is retried in the next style
            q = PROMPT.format(style=STYLES[(s0 + i) % len(STYLES)], details=", ".join(p.slots.values()), q=p.bank_text)
            out = provider.complete(q).text.strip().strip('"').strip()
            out = out.splitlines()[0].strip() if out else ""
            if keeps_details(out, p.slots) and out != p.bank_text:
                return out
        return p.bank_text
    return rw


def rewrite(probes: list[Probe], fn: Optional[Callable], secret: bytes, cache: Optional[dict] = None) -> list[Probe]:
    """Rewrite private and sentinel questions in place."""
    if fn is None:
        return probes
    for p in probes:
        if p.kind == "private":
            p.text = fn(p, secret)
        elif p.kind == "sentinel":
            if cache is not None and p.bank_text in cache:
                p.text = cache[p.bank_text]
            else:
                p.text = fn(p, secret)
                if cache is not None:
                    cache[p.bank_text] = p.text
    return probes
