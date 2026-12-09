"""Local state, plain JSON under ~/.beaconaudit (or BEACONAUDIT_HOME, or --home):

    secret                   32 random bytes, created once (sentinel questions, rewrite styles); never leaves the machine
    commits/<c>.json         commitments made with `beaconaudit commit` (nonce, time, bank)
    sessions/<service>/      one JSON per session: beacon record, questions, signals (+ answer text with --keep-text)
    sentinels-<bank>.json    rewritten sentinel questions, so the same questions are asked in every session

Sharing is a file: `beaconaudit export` writes the public-question signals of a session (no text, no private or
sentinel questions, no nonce). Other users' export files in one folder feed the comparison 'me vs. others'.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Optional

from .stats import Sample


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)[:80]


class Store:
    def __init__(self, root: Optional[str] = None):
        self.root = Path(root or os.environ.get("BEACONAUDIT_HOME") or Path.home() / ".beaconaudit")
        self.root.mkdir(parents=True, exist_ok=True)

    def secret(self) -> bytes:
        p = self.root / "secret"
        if not p.exists():
            p.write_bytes(os.urandom(32))
            os.chmod(p, 0o600)
        return p.read_bytes()

    def save_commit(self, value: str, nonce: bytes, t: float, bank_id: str) -> Path:
        d = self.root / "commits"
        d.mkdir(exist_ok=True)
        p = d / f"{value[:16]}.json"
        p.write_text(json.dumps({"commitment": value, "nonce": nonce.hex(), "time": t, "bank_id": bank_id}))
        os.chmod(p, 0o600)
        return p

    def load_commit(self, prefix: str) -> dict:
        hits = list((self.root / "commits").glob(f"{prefix[:16]}*.json"))
        if len(hits) != 1:
            raise FileNotFoundError(f"no unique commitment starting with {prefix}")
        return json.loads(hits[0].read_text())

    def save_session(self, source: str, session: str, payload: dict) -> Path:
        d = self.root / "sessions" / _slug(source)
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{session}.json"
        p.write_text(json.dumps(payload))
        return p

    def history(self, source: str, exclude: str, last: int = 4) -> list[Sample]:
        """Sentinel answers of the last earlier sessions with the same service."""
        d = self.root / "sessions" / _slug(source)
        if not d.exists():
            return []
        files = sorted((f for f in d.glob("*.json") if f.stem != exclude), key=lambda f: f.stat().st_mtime)[-last:]
        out = []
        for f in files:
            out += [Sample.from_dict(s) for s in json.loads(f.read_text())["samples"] if s["kind"] == "sentinel"]
        return out

    def sentinel_cache(self, bank_id: str) -> dict:
        p = self.root / f"sentinels-{_slug(bank_id)}.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def save_sentinel_cache(self, bank_id: str, cache: dict) -> None:
        (self.root / f"sentinels-{_slug(bank_id)}.json").write_text(json.dumps(cache, indent=1))


def export_public(payload: dict) -> dict:
    """What a user may share: public-question signals without text, and the public part of the beacon record."""
    rec = payload.get("beacon") or {}
    return {"format": "beaconaudit-share-v1", "bank_id": payload["bank_id"], "source": payload["source"],
            "session": payload["session"], "public_round": rec.get("public_round"),
            "public_signature": rec.get("public_signature"),
            "samples": [dict(s, text=None) for s in payload["samples"] if s["kind"] == "public"]}


def load_peers(folder: str, source: str, bank_id: str, own_session: str) -> list[Sample]:
    out = []
    for f in sorted(Path(folder).glob("*.json")):
        d = json.loads(f.read_text())
        if (d.get("format") == "beaconaudit-share-v1" and d["bank_id"] == bank_id and d["source"] == source
                and d["session"] != own_session):
            out += [Sample.from_dict(s) for s in d["samples"]]
    return out
