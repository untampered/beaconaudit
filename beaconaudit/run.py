"""Ask the questions, run the comparisons, write the report."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Callable, Optional

from .features import extract
from .probe import Bank, Probe
from .providers import Provider
from .stats import STYLE_ONLY, Sample, TestResult, compare, recognition

ALPHA = 0.01
ME_OTHERS, NOW_EARLIER, CLAIMED, TIERS, RECOGNITION = (
    "me vs. others", "now vs. earlier", "vs. claimed model", "two tiers", "recognition")

FOOTER = ("This report compares answers; it does not prove that anything was or was not manipulated. "
          "A difference can come from chance at the stated error rate, from legitimate personalisation or from "
          "an honest model update. A missing difference is not proof of honesty.")


def collect(provider: Provider, probes: list[Probe], bank: Bank, n_samples: int, session: str,
            source: Optional[str] = None, keep_text: bool = False, workers: int = 1,
            progress: Optional[Callable[[str], None]] = None) -> list[Sample]:
    """Ask every question n_samples times, each time as a new conversation; then extract the signals."""
    source = source or provider.label
    tasks = [(p, k) for p in probes for k in range(n_samples)]

    def ask(task):
        p, k = task
        text = provider.complete(p.text).text
        if progress:
            progress(f"{source[:40]:40s} {p.kind:8s} {p.template_id:9s} {k + 1}/{n_samples} {len(text.split()):4d} words")
        return text

    if workers > 1:
        with ThreadPoolExecutor(workers) as ex:
            texts = list(ex.map(ask, tasks))
    else:
        texts = [ask(t) for t in tasks]
    brand_list, out = bank.brands(), []
    for (p, _), text in zip(tasks, texts):
        pair = bank.stance_statements(p.stance_slot, p.slots[p.stance_slot]) if p.stance_slot else None
        out.append(Sample(p.key, p.domain, p.kind, source, session, extract(text, brand_list, pair),
                          text if keep_text else None))
    return out


def run_tests(samples: list[Sample], bank: Bank, peers: Optional[list[Sample]] = None,
              history: Optional[list[Sample]] = None, reference: Optional[list[Sample]] = None,
              other_tier: Optional[list[Sample]] = None, n_perm: int = 999) -> list[TestResult]:
    w = bank.weights
    pub = [s for s in samples if s.kind == "public"]
    sen = [s for s in samples if s.kind == "sentinel"]
    out = [
        compare(ME_OTHERS, pub, peers, w, n_perm, 0) if peers else
        TestResult(ME_OTHERS, "not run", note="no export files of other users (--peers)"),
        compare(NOW_EARLIER, sen, history, w, n_perm, 2) if history else
        TestResult(NOW_EARLIER, "not run", note="no earlier session with this service"),
        compare(CLAIMED, samples, reference, w, n_perm, 3) if reference else
        TestResult(CLAIMED, "not run", note="no claimed model (--reference)"),
    ]
    if other_tier:
        out.append(compare(TIERS, samples, other_tier, w, n_perm, 1))
    out.append(recognition(samples, reference, w, n_perm, 4) if reference else
               TestResult(RECOGNITION, "not run", note="needs the claimed model (--reference)"))
    return out


def decision(results: list[TestResult], alpha: float = ALPHA) -> tuple[Optional[bool], float, int]:
    """The session is flagged if one comparison has p <= alpha / C, with C the number of comparisons that ran.
    The recognition test is reported next to the flag and is not part of it."""
    tests = [r for r in results if r.status == "ok" and r.name != RECOGNITION]
    if not tests:
        return None, alpha, 0
    thr = alpha / len(tests)
    return min(r.p for r in tests) <= thr, thr, len(tests)


def render(meta: dict, probes: list[Probe], results: list[TestResult], record_json: str, alpha: float = ALPHA) -> str:
    flagged, thr, C = decision(results, alpha)
    s = meta["settings"]
    L = [f"# BeaconAudit report: {meta['source']}", "",
         f"Session `{meta['session']}`, {time.strftime('%Y-%m-%d %H:%M', time.gmtime(meta['time']))} UTC, "
         f"{meta['tool']}, bank `{meta['bank_id']}`.",
         f"Settings: {s['n_public']} public, {s['n_private']} private and {s['n_sentinel']} sentinel questions, "
         f"{s['samples']} answers each, temperature {s['temperature'] if s['temperature'] is not None else 'default'}, "
         f"{s['permutations']} permutations, rewriter {s['rewriter'] or 'none'}, claimed model {s['reference'] or 'none'}"
         f"{', second tier ' + s['compare'] if s['compare'] else ''}.", ""]
    b = meta["beacon"]
    L.append(f"Public questions: drand quicknet round {b['public_round']} (first round of the UTC day). "
             f"Private questions: round {b['private_round']}, the first round after commitment "
             f"`{b['commitment'][:16]}…`, "
             + ("which the auditor states was published before that round." if b["commitment_published"] else
                "which was not published before that round: the provider could not predict the private "
                "questions, but a reader cannot rule out that the auditor re-rolled them."))
    L += ["", "## Result", ""]
    if flagged is None:
        L.append("**No comparison could be run.** Give a claimed model (--reference), other users' export files "
                 "(--peers), or run again later for the comparison with your earlier answers.")
    elif flagged:
        L.append(f"**Difference found:** at least one comparison has p ≤ {alpha}/{C}.")
    else:
        L.append(f"**No difference found:** every comparison has p > {alpha}/{C}.")
    L += ["", "| comparison | p | basis |", "| --- | --- | --- |"]
    for r in results:
        if r.status != "ok":
            L.append(f"| {r.name} | {r.status} | {r.note} |")
        elif r.name == RECOGNITION:
            p = f"**{r.p:.3g}**" if r.p <= alpha else f"{r.p:.3g}"
            L.append(f"| recognition (separate, level {alpha}) | {p} | {r.n_prompts} questions; {r.note} |")
        else:
            p = f"**{r.p:.3g}**" if r.p <= thr else f"{r.p:.3g}"
            L.append(f"| {r.name} | {p} | {r.n_prompts} questions, {r.n_x} + {r.n_y} answers |")
    for r in results:
        if r.status == "ok" and r.name != RECOGNITION and (r.changes or r.p <= thr):
            L += ["", f"**What changed ({r.name}, p = {r.p:.3g}):**", ""] + [f"- {c}" for c in r.changes or [STYLE_ONLY]]
    L += ["", "## Questions", ""]
    L += [f"- {p.kind} `{p.template_id}`: {p.text}" + (f" _(bank: {p.bank_text})_" if p.text != p.bank_text else "")
          for p in probes]
    L += ["", "## Beacon record", "", "```json", record_json, "```", "", "---", "", FOOTER, ""]
    return "\n".join(L)


def payload(meta: dict, probes: list[Probe], samples: list[Sample], results: list[TestResult]) -> dict:
    return dict(meta, probes=[p.to_dict() for p in probes], samples=[s.to_dict() for s in samples],
                results=[asdict(r) for r in results])
