"""Public dice: drand quicknet rounds, verified locally, and the commitment that fixes the private questions.

Two seeds per session, both fixed by rule so that nobody can choose them (paper, Appendix A):

    public seed   = SHA256("beaconaudit/public/v2|" R(r_pub) "|" bank_id)
                    r_pub = first quicknet round after the start of the current UTC day. Everyone who audits
                    on the same day draws the same public questions, so their answers can be compared.

    private seed  = SHA256("beaconaudit/private/v2|" R(r_priv) "|" nonce "|" bank_id)
                    The auditor first commits to a secret nonce and the bank,
                    c = SHA256("beaconaudit/commit/v3|" nonce "|" bank_id), at time t_c, and
                    r_priv = first round after t_c. Nobody, the provider included, can predict the private
                    questions before r_priv, and if c was published before r_priv the auditor cannot re-roll
                    them, neither with a new nonce nor with an edited bank.

R(r) = SHA256(signature of round r). Each signature is checked against the pinned quicknet public key
(BLS on BLS12-381, RFC 9380 hash to curve).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Optional

from py_ecc.bls.g2_primitives import G1Compressed, G2Compressed, decompress_G1, decompress_G2
from py_ecc.bls.hash_to_curve import hash_to_G1
from py_ecc.optimized_bls12_381 import FQ12, G2, final_exponentiate, neg, pairing

from . import __version__

QUICKNET = {
    "chain_hash": "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971",
    "public_key": (
        "83cf0f2896adee7eb8b5f01fcad3912212c437e0073e911fb90022d3e760183c"
        "8c4b450b6a0a6c3ac6a5776a2d1064510d1fec758c921cc22b0e17e63aaf4bcb"
        "5ed66304de9cf809bd274ca73bab4af5a6e9c76a4bc09e76eae8991ef5ece45a"
    ),
    "period": 3,
    "genesis_time": 1692803367,
}
DRAND_DST = b"BLS_SIG_BLS12381G1_XMD:SHA-256_SSWU_RO_NUL_"
RELAYS_V2 = ["https://api.drand.sh", "https://api2.drand.sh", "https://api3.drand.sh"]
RELAYS_V1 = ["https://drand.cloudflare.com"]
EPOCH_SECONDS = 24 * 3600


class BeaconError(RuntimeError):
    pass


# ------------------------------------------------------------------ round arithmetic
def round_at(ts: float) -> int:
    """Latest round published at unix time ts (round r is published at genesis + (r - 1) * period)."""
    g, p = QUICKNET["genesis_time"], QUICKNET["period"]
    return 0 if ts < g else int((ts - g) // p) + 1


def round_time(r: int) -> int:
    return QUICKNET["genesis_time"] + (r - 1) * QUICKNET["period"]


def round_after(ts: float) -> int:
    """First round published strictly after ts."""
    return round_at(ts) + 1


def epoch_start(ts: float, epoch_seconds: int = EPOCH_SECONDS) -> int:
    return int(ts // epoch_seconds) * epoch_seconds


def public_round(ts: float, epoch_seconds: int = EPOCH_SECONDS) -> int:
    """The round that fixes the public questions of the epoch (UTC day) containing ts."""
    return round_after(epoch_start(ts, epoch_seconds))


# ------------------------------------------------------------------ BLS verification
def _message(r: int) -> bytes:
    return hashlib.sha256(int(r).to_bytes(8, "big")).digest()


def _g1(h: str):
    b = bytes.fromhex(h)
    if len(b) != 48:
        raise ValueError("a G1 signature has 48 bytes")
    return decompress_G1(G1Compressed(int.from_bytes(b, "big")))


def _g2(h: str):
    b = bytes.fromhex(h)
    if len(b) != 96:
        raise ValueError("a G2 public key has 96 bytes")
    return decompress_G2(G2Compressed((int.from_bytes(b[:48], "big"), int.from_bytes(b[48:], "big"))))


def verify_signature(r: int, signature_hex: str, public_key_hex: str = QUICKNET["public_key"]) -> bool:
    """e(sig, g2) == e(H(r), pk). About 0.3 s in pure Python."""
    try:
        sig, pk = _g1(signature_hex), _g2(public_key_hex)
    except Exception:
        return False
    hm = hash_to_G1(_message(r), DRAND_DST, hashlib.sha256)
    prod = pairing(neg(G2), sig, final_exponentiate=False) * pairing(pk, hm, final_exponentiate=False)
    return final_exponentiate(prod) == FQ12.one()


def randomness(signature_hex: str) -> bytes:
    return hashlib.sha256(bytes.fromhex(signature_hex)).digest()


# ------------------------------------------------------------------ fetching
def fetch_round(r: int, timeout: float = 10.0) -> str:
    """Fetch the signature of round r from any relay and verify it; raise if no relay gives a valid one."""
    import httpx
    ch = QUICKNET["chain_hash"]
    urls = [f"{u}/v2/chains/{ch}/rounds/{r}" for u in RELAYS_V2] + [f"{u}/{ch}/public/{r}" for u in RELAYS_V1]
    errors = []
    with httpx.Client(timeout=timeout, headers={"User-Agent": f"beaconaudit/{__version__}"}) as c:
        for url in urls:
            try:
                resp = c.get(url)
                resp.raise_for_status()
                sig = resp.json()["signature"]
                if verify_signature(r, sig):
                    return sig
                errors.append(f"{url}: signature does not verify")
            except Exception as e:
                errors.append(f"{url}: {e}")
    raise BeaconError(f"could not fetch a verified drand round {r}:\n  " + "\n  ".join(errors))


def wait_for_round(r: int, timeout: float = 10.0) -> str:
    delay = round_time(r) - time.time() + 0.5
    if delay > 0:
        time.sleep(delay)
    return fetch_round(r, timeout)


# ------------------------------------------------------------------ commitment, seeds, records
def commitment(nonce: bytes, bank_id: str) -> str:
    return hashlib.sha256(b"beaconaudit/commit/v3|" + nonce + b"|" + bank_id.encode()).hexdigest()


def public_seed(sig_hex: str, bank_id: str) -> bytes:
    return hashlib.sha256(b"beaconaudit/public/v2|" + randomness(sig_hex) + b"|" + bank_id.encode()).digest()


def private_seed(sig_hex: str, nonce: bytes, bank_id: str) -> bytes:
    return hashlib.sha256(b"beaconaudit/private/v2|" + randomness(sig_hex) + b"|" + nonce + b"|"
                          + bank_id.encode()).digest()


@dataclass
class Commit:
    nonce: bytes
    time: float
    bank_id: str

    @property
    def value(self) -> str:
        return commitment(self.nonce, self.bank_id)


def new_commit(bank_id: str, now: Optional[float] = None) -> Commit:
    return Commit(os.urandom(32), now if now is not None else time.time(), bank_id)


@dataclass
class BeaconRecord:
    bank_id: str
    epoch_seconds: int
    public_round: int
    public_signature: str
    commitment: str
    commit_time: float
    private_round: int
    private_signature: str
    nonce: Optional[str] = None             # hex, only if the auditor reveals it
    commitment_published: bool = False      # the auditor states that c was published before private_round

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @staticmethod
    def from_json(s: str) -> "BeaconRecord":
        return BeaconRecord(**json.loads(s))


def fetch_record(commit: Commit, published: bool = False, epoch_seconds: int = EPOCH_SECONDS) -> BeaconRecord:
    """Fetch and verify both rounds for a session that committed at commit.time."""
    if epoch_start(time.time(), epoch_seconds) != epoch_start(commit.time, epoch_seconds):
        raise BeaconError("the commitment is from an earlier UTC day; create a new one with `beaconaudit commit`")
    rp, rq = public_round(commit.time, epoch_seconds), round_after(commit.time)
    return BeaconRecord(bank_id=commit.bank_id, epoch_seconds=epoch_seconds, public_round=rp,
                        public_signature=fetch_round(rp), commitment=commit.value, commit_time=commit.time,
                        private_round=rq, private_signature=wait_for_round(rq), commitment_published=published)


def seeds(rec: BeaconRecord, nonce: bytes) -> tuple[bytes, bytes]:
    return public_seed(rec.public_signature, rec.bank_id), private_seed(rec.private_signature, nonce, rec.bank_id)


def verify_record(rec: BeaconRecord) -> dict:
    """Everything a third party can check offline. That the commitment was public before the private round
    needs evidence outside the record (a dated git commit, a timestamp, an e-mail)."""
    out = {
        "public signature valid": verify_signature(rec.public_round, rec.public_signature),
        "private signature valid": verify_signature(rec.private_round, rec.private_signature),
        "public round follows the day rule": rec.public_round == public_round(rec.commit_time, rec.epoch_seconds),
        "private round follows the commitment": rec.private_round == round_after(rec.commit_time),
        "nonce and bank match the commitment": None,
    }
    if rec.nonce is not None:
        out["nonce and bank match the commitment"] = commitment(bytes.fromhex(rec.nonce), rec.bank_id) == rec.commitment
    return out
