"""Gate check G7: canary analysis on serving metrics (report 5 / 8.7, B4).

A new release runs as one extra pod next to the stable pods behind the same Service,
so it receives a share of the live traffic. While it runs, its metrics are read from
Prometheus and compared with the stable pods. The rule and its thresholds are fixed
before the experiment (not tuned on its results):

  rollback  if canary error rate > MAX_ERR (1 %)
            or canary p95 latency > max(P95_ABS_MS, P95_REL x stable p95)
               (P95_ABS_MS = 100 ms is the PR2 latency target)
  promote   if the full observation window passed without a violation and the canary
            served at least MIN_REQUESTS requests
  otherwise inconclusive (too little traffic): treated as "do not promote"

Decisions are only taken once MIN_REQUESTS canary requests have been seen, so a single
slow or failed request at start-up cannot trigger a rollback on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_ERR = 0.01
P95_ABS_MS = 100.0
P95_REL = 1.5
MIN_REQUESTS = 30

CANARY_POD = 'pod=~"lagguard-serve-canary-.*"'
STABLE_POD = 'app="lagguard-serve",pod!~"lagguard-serve-canary-.*"'


@dataclass
class CanaryMetrics:
    requests: float          # canary requests in the window
    errors: float            # canary requests with status "error"
    p95_ms: float | None     # canary p95 latency
    stable_p95_ms: float | None

    @property
    def error_rate(self) -> float:
        return self.errors / self.requests if self.requests else 0.0


def p95_limit(stable_p95_ms: float | None) -> float:
    return max(P95_ABS_MS, P95_REL * stable_p95_ms) if stable_p95_ms else P95_ABS_MS


def decide(m: CanaryMetrics, window_done: bool) -> tuple[str, str]:
    """Return (decision, reason); decision in rollback / continue / promote / inconclusive."""
    if m.requests >= MIN_REQUESTS:
        if m.error_rate > MAX_ERR:
            return "rollback", f"error rate {m.error_rate:.1%} > {MAX_ERR:.0%}"
        lim = p95_limit(m.stable_p95_ms)
        if m.p95_ms is not None and m.p95_ms > lim:
            return "rollback", f"p95 {m.p95_ms:.0f} ms > {lim:.0f} ms"
    if not window_done:
        return "continue", ""
    if m.requests < MIN_REQUESTS:
        return "inconclusive", f"only {m.requests:.0f} canary requests"
    return "promote", "no violation in the window"


def queries(window_s: int) -> dict[str, str]:
    """PromQL for the canary and stable pods over the last `window_s` seconds."""
    w = f"[{window_s}s]"

    def p95(sel: str) -> str:
        return (f"histogram_quantile(0.95, sum by (le)"
                f"(increase(predict_latency_seconds_bucket{{{sel}}}{w})))")

    return {
        "requests": f"sum(increase(predict_requests_total{{{CANARY_POD}}}{w}))",
        "errors": f'sum(increase(predict_requests_total{{{CANARY_POD},status="error"}}{w}))',
        "p95": p95(CANARY_POD),
        "stable_p95": p95(STABLE_POD),
    }
