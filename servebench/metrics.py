"""Turn raw request records into honest capacity numbers.

Three choices here matter more than anything else in the harness:

1. Throughput is counted at departure. A request counts only if it finished
   inside the measurement window. Counting requests that were sent in the window
   and finished "eventually" tracks the offered load even while the queue grows
   without bound, so it hides overload. Both are reported; departure is the
   headline.
2. Backlog is measured directly. If more requests are in flight at the end of
   the window than at the start, the server is not keeping up, whatever the
   throughput number says.
3. The client is checked too. If requests left the client late, or fewer left
   than were scheduled, the client was the bottleneck and the result is a floor
   for the server, not its ceiling.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .load import Record


def percentile(values: list[float], q: float) -> float | None:
    vals = sorted(v for v in values if v is not None)
    if not vals:
        return None
    idx = min(len(vals) - 1, max(0, round(q * (len(vals) - 1))))
    return vals[idx]


def in_flight_at(records: list[Record], t: float) -> int:
    """Requests dispatched before t and not yet finished at t, across ALL records (including warm-up)."""
    return sum(
        1
        for r in records
        if r.dispatched is not None and r.dispatched <= t and (r.done is None or r.done > t)
    )


@dataclass
class Summary:
    offered_rate: float
    scheduled_rate: float
    dispatched_rate: float
    departure_rps: float
    eventual_success_rps: float
    backlog_start: int
    backlog_end: int
    ttft_p50: float | None
    ttft_p95: float | None
    latency_p50: float | None
    latency_p95: float | None
    dispatch_lag_p95: float | None
    errors: dict
    client_limited: bool

    @property
    def backlog_delta(self) -> int:
        return self.backlog_end - self.backlog_start

    def meets(self, ttft_p95_max: float, latency_p95_max: float, max_backlog_growth: int = 2) -> bool:
        """True if this run held the SLO without the queue growing."""
        return (
            not self.errors
            and self.ttft_p95 is not None
            and self.ttft_p95 <= ttft_p95_max
            and self.latency_p95 is not None
            and self.latency_p95 <= latency_p95_max
            and self.backlog_delta <= max_backlog_growth
        )


def summarize(
    records: list[Record],
    offered_rate: float,
    window: tuple[float, float],
    lag_limit: float = 0.05,
    shortfall_limit: float = 0.05,
) -> Summary:
    lo, hi = window
    span = hi - lo

    scheduled = [r for r in records if lo <= r.scheduled < hi]
    dispatched = [r for r in records if r.dispatched is not None and lo <= r.dispatched < hi]
    departed_ok = [r for r in records if r.status == "ok" and r.done is not None and lo <= r.done < hi]
    cohort_ok = [r for r in dispatched if r.status == "ok"]

    errors = Counter(
        (r.error or r.status).split(":")[0] for r in dispatched if r.status not in ("ok", "pending")
    )

    scheduled_rate = len(scheduled) / span
    dispatched_rate = len(dispatched) / span
    lag_p95 = percentile([r.dispatch_lag for r in dispatched], 0.95)

    # Compare with what was actually scheduled in the window, not the nominal rate:
    # a finite Poisson sample legitimately lands below nominal at low rates.
    shortfall = (scheduled_rate - dispatched_rate) / scheduled_rate if scheduled_rate else 0.0
    client_limited = (lag_p95 is not None and lag_p95 > lag_limit) or shortfall > shortfall_limit

    return Summary(
        offered_rate=offered_rate,
        scheduled_rate=scheduled_rate,
        dispatched_rate=dispatched_rate,
        departure_rps=len(departed_ok) / span,
        eventual_success_rps=len(cohort_ok) / span,
        backlog_start=in_flight_at(records, lo),
        backlog_end=in_flight_at(records, hi),
        ttft_p50=percentile([r.ttft for r in cohort_ok], 0.50),
        ttft_p95=percentile([r.ttft for r in cohort_ok], 0.95),
        latency_p50=percentile([r.latency for r in cohort_ok], 0.50),
        latency_p95=percentile([r.latency for r in cohort_ok], 0.95),
        dispatch_lag_p95=lag_p95,
        errors=dict(errors),
        client_limited=client_limited,
    )
