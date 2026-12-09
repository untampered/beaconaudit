"""beaconaudit command line.

    beaconaudit commit                     create a commitment to publish before an audit
    beaconaudit run --provider SPEC [...]  run an audit session; writes the report and the beacon record
    beaconaudit verify RECORD.json         check a beacon record offline and recompute its questions
    beaconaudit export SESSION.json        write the public-question signals of a session for other users

State (secret, commitments, sessions) is kept in ~/.beaconaudit, or in BEACONAUDIT_HOME.
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
from pathlib import Path

from . import __version__
from . import beacon as B
from .probe import derive, load_bank, session_probes
from .providers import make_provider
from .rewrite import model_rewriter, rewrite
from .run import ALPHA, collect, payload, render, run_tests
from .store import Store, export_public, load_peers


def cmd_commit(a):
    bank, st = load_bank(), Store()
    c = B.new_commit(bank.version_id)
    st.save_commit(c.value, c.nonce, c.time, c.bank_id)
    print(f"{c.value}  bank {c.bank_id}")
    print(f"Publish this line now (a git commit, a timestamp service, an e-mail to a co-auditor), together with the "
          f"service, the claimed model, the question counts and the settings you will use. Then run "
          f"`beaconaudit run --commit {c.value[:16]} --published ...` today (UTC). The private questions are fixed by "
          f"drand round {B.round_after(c.time)}. Publish a report for every commitment, also for an aborted run.",
          file=sys.stderr)


def cmd_run(a):
    if a.samples < 2:
        sys.exit("--samples must be at least 2: the test needs two answers per question on each side")
    bank, st = load_bank(), Store()
    if a.commit:
        d = st.load_commit(a.commit)
        commit = B.Commit(bytes.fromhex(d["nonce"]), d["time"], d["bank_id"])
        if commit.bank_id != bank.version_id:
            sys.exit(f"the commitment is to bank {commit.bank_id}, not to {bank.version_id}")
    elif a.published:
        sys.exit("--published needs --commit")
    else:
        commit = B.new_commit(bank.version_id)
    rec = B.fetch_record(commit, published=a.published)
    secret = st.secret()
    probes = session_probes(bank, *B.seeds(rec, commit.nonce), secret, a.n_public, a.n_private, a.n_sentinel)
    if a.rewriter:
        cache = st.sentinel_cache(bank.version_id)
        rewrite(probes, model_rewriter(make_provider(a.rewriter)), secret, cache)
        st.save_sentinel_cache(bank.version_id, cache)

    session = secrets.token_hex(6)
    progress = (lambda m: print(m, file=sys.stderr)) if a.verbose else None

    def ask(spec, keep):
        prov = make_provider(spec, temperature=a.temperature)
        return prov.label, collect(prov, probes, bank, a.samples, session, keep_text=keep, workers=a.workers,
                                   progress=progress)

    source, samples = ask(a.provider, a.keep_text)
    reference = ask(a.reference, False)[1] if a.reference else None
    other = ask(a.compare, False)[1] if a.compare else None
    peers = load_peers(a.peers, source, bank.version_id, session) if a.peers else None
    results = run_tests(samples, bank, peers=peers, history=st.history(source, session), reference=reference,
                        other_tier=other, n_perm=a.permutations)

    rec.nonce = commit.nonce.hex() if a.reveal else None
    settings = {"n_public": a.n_public, "n_private": a.n_private, "n_sentinel": a.n_sentinel, "samples": a.samples,
                "temperature": a.temperature, "permutations": a.permutations,
                **{k: v and v.split("?")[0] for k, v in (("rewriter", a.rewriter), ("reference", a.reference),
                                                         ("compare", a.compare))}}
    meta = {"tool": f"beaconaudit {__version__}", "session": session, "source": source, "bank_id": bank.version_id,
            "settings": settings, "beacon": json.loads(rec.to_json()), "time": int(time.time())}
    saved = st.save_session(source, session, payload(meta, probes, samples, results))
    report = render(meta, probes, results, rec.to_json(), a.alpha)
    out = Path(a.out or f"beaconaudit-{session}.md")
    out.write_text(report)
    out.with_suffix(".beacon.json").write_text(rec.to_json())
    print(report)
    print(f"\nreport: {out} and {out.with_suffix('.beacon.json')}; session: {saved}", file=sys.stderr)


def cmd_verify(a):
    rec = B.BeaconRecord.from_json(Path(a.record).read_text())
    checks = B.verify_record(rec)
    for k, v in checks.items():
        print(f"{k:38s} {'not revealed' if v is None else 'yes' if v else 'NO'}")
    print(f"{'auditor states it was published':38s} {'yes' if rec.commitment_published else 'no'}")
    bank = load_bank()
    if bank.version_id != rec.bank_id:
        print(f"\nquestions not recomputed: the record uses bank {rec.bank_id}, this copy has {bank.version_id}")
    else:
        kinds = [("public", B.public_seed(rec.public_signature, rec.bank_id))]
        if rec.nonce:
            kinds.append(("private", B.private_seed(rec.private_signature, bytes.fromhex(rec.nonce), rec.bank_id)))
        for kind, seed in kinds:
            print(f"\n{kind} questions:")
            for p in derive(bank, seed, a.n, kind):
                print(f"  {p.domain:9s} {p.template_id:9s} {p.text}")
    sys.exit(0 if all(v is not False for v in checks.values()) else 1)


def cmd_export(a):
    d = json.loads(Path(a.session).read_text())
    out = Path(a.out or f"share-{d['session']}.json")
    out.write_text(json.dumps(export_public(d)))
    print(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="beaconaudit", description="Test a language-model service by brute force, "
                                 "with questions chosen by public dice.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("commit", help="create a commitment to publish before an audit").set_defaults(f=cmd_commit)

    s = sub.add_parser("run", help="run an audit session")
    s.add_argument("--provider", required=True, help="the audited service: MODEL@BASE_URL[?key=ENV_VAR&...]")
    s.add_argument("--reference", help="the open-weight model the service claims to serve (same format)")
    s.add_argument("--compare", help="a second tier of the same service, asked the same questions")
    s.add_argument("--peers", help="folder with other users' export files from the same day")
    s.add_argument("--rewriter", help="model that rewrites the private and sentinel questions (same format)")
    s.add_argument("--commit", help="first hex digits of a commitment made with `beaconaudit commit`")
    s.add_argument("--published", action="store_true", help="state that the commitment was published before the run")
    s.add_argument("--reveal", action="store_true", help="write the nonce into the beacon record")
    s.add_argument("--n-public", type=int, default=12)
    s.add_argument("--n-private", type=int, default=12)
    s.add_argument("--n-sentinel", type=int, default=12)
    s.add_argument("--samples", type=int, default=3, help="answers per question (default 3)")
    s.add_argument("--temperature", type=float, help="sampling temperature (default: the service's default)")
    s.add_argument("--workers", type=int, default=1, help="requests in parallel (default 1)")
    s.add_argument("--permutations", type=int, default=999)
    s.add_argument("--alpha", type=float, default=ALPHA, help="session level (default 0.01)")
    s.add_argument("--keep-text", action="store_true", help="store the answer texts in the local session file")
    s.add_argument("--out", help="report file (default beaconaudit-<session>.md)")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(f=cmd_run)

    s = sub.add_parser("verify", help="check a beacon record offline and recompute its questions")
    s.add_argument("record")
    s.add_argument("-n", type=int, default=12, help="questions per kind to recompute (default 12)")
    s.set_defaults(f=cmd_verify)

    s = sub.add_parser("export", help="write the public-question signals of a session for other users")
    s.add_argument("session")
    s.add_argument("--out")
    s.set_defaults(f=cmd_export)

    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
