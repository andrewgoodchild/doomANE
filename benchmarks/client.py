"""Minimal client for a Jev-shaped `/v1/systemone` endpoint.

Answer normalisation: every answer becomes a probability dict over the question's own option
keys (noul -> {"true": p, "false": 1-p}; choice -> probabilities as returned; score ->
probabilities keyed by level index as strings).
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, Optional, Tuple


class DecisionClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8008", model: str = "laya", timeout: float = 300.0,
                 api_key: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.api_key = api_key

    def systemone(self, state: Any, questions: Dict[str, dict]) -> Tuple[dict, float]:
        body = json.dumps({"model": self.model, "state": state, "questions": questions}).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/v1/systemone", data=body, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {e.read()[:400]!r}") from None
        return out, time.perf_counter() - t0


def answer_probs(q: dict, answer: dict) -> Dict[str, float]:
    """Probabilities over the question's option keys, in a type-independent dict."""
    t = q["type"]
    if t == "noul":
        p = float(answer["noul"])
        return {"true": p, "false": 1.0 - p}
    probs = answer.get("probabilities") or {}
    if t == "score":
        return {str(k): float(v) for k, v in probs.items()}
    return {str(k): float(v) for k, v in probs.items()}


def argmax(probs: Dict[str, float]) -> str:
    return max(probs, key=probs.get)
