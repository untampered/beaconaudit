"""Where answers come from.

A provider spec is

    MODEL@BASE_URL[?OPTIONS]  any OpenAI-compatible chat API (POST BASE_URL/chat/completions), for example
                              some-model@https://api.example.com/v1?key=API_KEY&max_tokens=900
                              some-open-model@http://localhost:8000/v1        (a local server)

OPTIONS, joined by '&':
    key=ENV_VAR     name of the environment variable that holds the API key (the key itself never appears
                    in a spec, a label, a report or a session file)
    max_tokens=N    cap on the answer length (default 600; reasoning tokens count against it)
    effort=LEVEL    reasoning_effort for reasoning models, for example low

Every call is a new single-turn conversation without a system prompt. <think> blocks are removed, and an
empty answer is never scored: it is asked again, and after three empty answers the run stops.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Optional
from urllib.parse import urlsplit

MAX_TOKENS = 600
_THINK = re.compile(r"<think>.*?</think>\s*", re.S)
_RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


@dataclass
class Completion:
    text: str
    model: str


class Provider:
    label = "base"

    def complete(self, prompt: str) -> Completion:
        raise NotImplementedError


class ChatAPI(Provider):
    """OpenAI-compatible /chat/completions."""

    def __init__(self, model: str, base_url: str, key_env: Optional[str] = None, max_tokens: int = MAX_TOKENS,
                 effort: Optional[str] = None, temperature: Optional[float] = None, timeout: float = 180.0):
        import httpx
        self.model, self.url = model, base_url.rstrip("/") + "/chat/completions"
        self.label = f"{model}@{urlsplit(base_url).hostname}"
        self.max_tokens, self.effort, self.temperature = int(max_tokens), effort, temperature
        self.headers = {}
        if key_env:
            key = os.environ.get(key_env)
            if not key:
                raise RuntimeError(f"the environment variable {key_env} is not set")
            self.headers["Authorization"] = f"Bearer {key}"
        self.http = httpx.Client(timeout=timeout)
        self._cap_field = "max_tokens"      # some APIs accept only max_completion_tokens

    def _body(self, prompt: str) -> dict:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}], self._cap_field: self.max_tokens}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.effort:
            body["reasoning_effort"] = self.effort
        return body

    def _post(self, prompt: str) -> dict:
        import httpx
        for attempt in range(10):
            try:
                r = self.http.post(self.url, json=self._body(prompt), headers=self.headers)
            except httpx.TransportError:                     # network drop or timeout: wait and send again
                if attempt == 9:
                    raise
                time.sleep(min(2 ** attempt * 2, 120))
                continue
            if r.status_code in _RETRY_STATUS and attempt < 9:
                time.sleep(_retry_after(r) or min(2 ** attempt * 2, 120))
                continue
            if r.status_code == 400 and "max_completion_tokens" in r.text and self._cap_field == "max_tokens":
                self._cap_field = "max_completion_tokens"
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"{self.label}: HTTP {r.status_code}: {r.text[:300]}")
            return r.json()
        raise RuntimeError(f"{self.label}: no answer after 10 attempts")

    def complete(self, prompt: str) -> Completion:
        for attempt in range(3):
            j = self._post(prompt)
            msg = (j.get("choices") or [{}])[0].get("message") or {}
            text = _THINK.sub("", msg.get("content") or "").strip()
            if text:
                return Completion(text, j.get("model", self.model))
            time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"{self.label}: empty answer three times; for a reasoning model raise max_tokens "
                           "or lower effort in the spec")


def _retry_after(r) -> float:
    try:
        return min(120.0, max(1.0, float(r.headers.get("retry-after"))))
    except (TypeError, ValueError):
        return 0.0


def make_provider(spec: str, temperature: Optional[float] = None) -> Provider:
    target, _, query = spec.partition("?")
    model, _, base = target.rpartition("@")
    if not model or not base.startswith(("http://", "https://")):
        raise ValueError(f"provider spec {spec!r}: expected MODEL@BASE_URL[?OPTIONS]")
    opts = {}
    for o in filter(None, query.split("&")):
        k, eq, v = o.partition("=")
        if not eq or k not in ("key", "max_tokens", "effort"):
            raise ValueError(f"provider spec {spec!r}: unknown option {o!r} (known: key, max_tokens, effort)")
        opts[k] = v
    return ChatAPI(model, base, key_env=opts.get("key"), max_tokens=int(opts.get("max_tokens", MAX_TOKENS)),
                   effort=opts.get("effort"), temperature=temperature)
