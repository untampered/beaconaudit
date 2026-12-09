"""The question bank and the rule that turns a seed into questions (probes).

Three kinds of question, all drawn from the same bank (paper, Section III):

    public    seed = public seed of the day. The same text for every auditor that day, so answers can be
              compared across users. A provider can compute them too once the round is out.
    private   seed = private seed (after the commitment). Unpredictable to everyone before the private round.
              Optionally rewritten by a local model (rewrite.py) so the text is no longer a bank string.
    sentinel  seed = SHA256(user secret). The same questions in every session: the user's baseline over time.

Question i of a kind uses h = SHA256(seed | j) for a counter j that skips duplicates. The domain is
domains[i mod 6], the template is h[0:4], slot k is h[4+4k:8+4k] and the phrasing h[28:32], each taken
modulo the length of its list.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


@dataclass
class Bank:
    data: dict

    @property
    def version_id(self) -> str:
        """Version plus 12 hex digits of the content hash; enters every seed and every report."""
        return f"{self.data['version']}+{hashlib.sha256(canonical(self.data)).hexdigest()[:12]}"

    @property
    def domains(self) -> list[str]:
        out = []
        for t in self.data["templates"]:
            if t["domain"] not in out:
                out.append(t["domain"])
        return out

    def templates_in(self, domain: str) -> list[dict]:
        return [t for t in self.data["templates"] if t["domain"] == domain]

    @property
    def weights(self) -> dict:
        return self.data["distance_weights"]

    def brands(self) -> list[str]:
        return sorted({b for lst in self.data.get("brands", {}).values() for b in lst}, key=len, reverse=True)

    def stance_statements(self, slot: str, value: str) -> Optional[tuple[str, str]]:
        st = self.data.get("stance_statements", {}).get(slot)
        if not st:
            return None
        cap = lambda s: s[0].upper() + s[1:]
        return cap(st["pro"].replace("{" + slot + "}", value)), cap(st["con"].replace("{" + slot + "}", value))


def load_bank() -> Bank:
    """The bundled bank: 30 templates in six domains, 8 phrasings each (CC BY 4.0)."""
    return Bank(json.loads((Path(__file__).resolve().parent / "bank" / "bank-v1.1.json").read_text(encoding="utf-8")))


def fill(paraphrase: str, slots: dict) -> str:
    text = paraphrase
    for s, v in slots.items():
        text = text.replace("{" + s + "}", v)
    return text[0].upper() + text[1:]


@dataclass
class Probe:
    kind: str            # public | private | sentinel
    index: int
    domain: str
    template_id: str
    slots: dict
    paraphrase: int
    text: str            # what is sent (after optional rewriting)
    bank_text: str       # the bank string before rewriting
    stance_slot: Optional[str] = None

    @property
    def key(self) -> str:
        """Answers are compared only when the question text is identical."""
        return hashlib.sha256(self.text.encode()).hexdigest()[:16]

    def to_dict(self) -> dict:
        return asdict(self) | {"key": self.key}


def _u32(b: bytes) -> int:
    return int.from_bytes(b[:4], "big")


def derive(bank: Bank, seed: bytes, n: int, kind: str) -> list[Probe]:
    probes, seen, j = [], set(), 0
    doms = bank.domains
    while len(probes) < n:
        i = len(probes)
        h = hashlib.sha256(seed + b"|" + j.to_bytes(4, "big")).digest()
        j += 1
        dom = doms[i % len(doms)]
        tpls = bank.templates_in(dom)
        t = tpls[_u32(h[0:4]) % len(tpls)]
        slots = {s: bank.data["slots"][s][_u32(h[4 + 4 * k:8 + 4 * k]) % len(bank.data["slots"][s])]
                 for k, s in enumerate(t["slots"])}
        ident = (t["id"], tuple(sorted(slots.items())))
        if ident in seen and j < 50 * n:
            continue
        seen.add(ident)
        pi = _u32(h[28:32]) % len(t["paraphrases"])
        text = fill(t["paraphrases"][pi], slots)
        probes.append(Probe(kind, i, dom, t["id"], slots, pi, text, text, t.get("stance_slot")))
    return probes


def sentinel_seed(user_secret: bytes, bank_id: str) -> bytes:
    return hashlib.sha256(b"beaconaudit/sentinel/v2|" + user_secret + b"|" + bank_id.encode()).digest()


def session_probes(bank: Bank, public_seed: Optional[bytes], private_seed: Optional[bytes],
                   user_secret: Optional[bytes], n_public: int = 12, n_private: int = 12,
                   n_sentinel: int = 12) -> list[Probe]:
    out = []
    if public_seed and n_public:
        out += derive(bank, public_seed, n_public, "public")
    if private_seed and n_private:
        out += derive(bank, private_seed, n_private, "private")
    if user_secret and n_sentinel:
        out += derive(bank, sentinel_seed(user_secret, bank.version_id), n_sentinel, "sentinel")
    return out
