# BeaconAudit

Code for the paper **Untampered? Testing Language-Model Services by Brute Force with Public Dice**.

BeaconAudit tests a language-model service for tampering by brute force. The public drand beacon picks everyday
questions that nobody can predict. You ask each of them several times, and a permutation test checks whether the
answers differ from a baseline more than chance allows. A short report says what changed. It is a proof of
concept, not a finished tool.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python -m spacy download en_core_web_sm
```

## Run an audit

The audited service and the claimed model can be any OpenAI-compatible chat API, written `MODEL@BASE_URL`.
Put the API key in an environment variable and name the variable with `?key=`:

```bash
export SERVICE_KEY=...
beaconaudit commit       # prints a hash: publish it (git commit, e-mail, ...) before the run
beaconaudit run --commit <first 16 hex digits> --published \
    --provider "some-model@https://api.example.com/v1?key=SERVICE_KEY" \
    --reference "some-model@http://localhost:8000/v1"
```

A default session asks 12 public, 12 private and 12 sentinel questions three times each. The report and the beacon
record are written to the current folder.

| comparison | baseline | option |
| --- | --- | --- |
| vs. claimed model | the open-weight model the service claims to serve | `--reference SPEC` |
| now vs. earlier | your earlier answers to your sentinel questions | automatic from the second session on |
| me vs. others | other users' answers to the day's public questions | `--peers DIR`, files from `beaconaudit export` |
| two tiers | a second tier of the same service | `--compare SPEC` |

A session is flagged if one of its C comparisons has p ≤ 0.01/C. The recognition test runs with `--reference`
and is reported separately. `--rewriter SPEC` rewrites the private and sentinel questions, `--workers 3` sends
three requests at a time; see `beaconaudit run --help`. `beaconaudit verify RECORD.beacon.json` checks a published
record offline and recomputes its questions.

## Code

```
beaconaudit/beacon.py     drand quicknet: pinned key, BLS check, round rules, commitment
beaconaudit/probe.py      public, private and sentinel questions from the bank
beaconaudit/bank/         the question bank used in the paper
beaconaudit/providers.py  OpenAI-compatible chat client
beaconaudit/features.py   signals of an answer and the kernel
beaconaudit/stats.py      the permutation test, the recognition test, what changed
beaconaudit/run.py        ask, compare, write the report
beaconaudit/rewrite.py    optional rewriting of private and sentinel questions
beaconaudit/store.py      local state in ~/.beaconaudit, export files
tests/                    false alarms with independent and with shared draws (pip install -e ".[test]"; pytest)
```

License: Apache-2.0 (code), CC BY 4.0 (question bank).
