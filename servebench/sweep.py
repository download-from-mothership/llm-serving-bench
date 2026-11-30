"""Step the offered load up until the SLO breaks, and report what that proves."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace

from .load import RunConfig, run
from .metrics import Summary, summarize


@dataclass
class SLO:
    ttft_p95: float = 2.0      # seconds to first token, 95th percentile
    latency_p95: float = 30.0  # seconds end to end, 95th percentile
    max_backlog_growth: int = 2


@dataclass
class SweepResult:
    runs: list[Summary]
    capacity_rps: float | None
    is_floor: bool
    note: str

    def headroom(self, peak_demand_rps: float) -> float | None:
        if not self.capacity_rps or peak_demand_rps <= 0:
            return None
        return self.capacity_rps / peak_demand_rps


def judge(runs: list[Summary], slo: SLO) -> SweepResult:
    """Capacity is the highest offered rate that held the SLO.

    If the client limited any passing run, or the first failing run, the number
    is a floor: the server may do better, but this test cannot show it.
    """
    passing = [s for s in runs if s.meets(slo.ttft_p95, slo.latency_p95, slo.max_backlog_growth)]
    if not passing:
        return SweepResult(runs, None, False, "No rate held the SLO.")
    best = max(passing, key=lambda s: s.offered_rate)
    failing_above = [s for s in runs if s.offered_rate > best.offered_rate]
    first_fail = min(failing_above, key=lambda s: s.offered_rate) if failing_above else None

    if any(s.client_limited for s in passing) or (first_fail and first_fail.client_limited):
        return SweepResult(runs, best.departure_rps, True,
                           "Client-limited: treat this as a floor, not the server's ceiling.")
    if first_fail is None:
        return SweepResult(runs, best.departure_rps, True,
                           "Every tested rate passed: this is a floor. Extend the sweep to find the ceiling.")
    return SweepResult(runs, best.departure_rps, False,
                       f"SLO held at {best.offered_rate:g} req/s and broke at {first_fail.offered_rate:g} req/s.")


async def sweep(base: RunConfig, rates: list[float], slo: SLO, stop_after_fail: bool = True) -> SweepResult:
    runs: list[Summary] = []
    for rate in sorted(rates):
        cfg = replace(base, rate=rate)
        records = await run(cfg)
        window = (cfg.warmup, cfg.warmup + cfg.measure)
        s = summarize(records, rate, window)
        runs.append(s)
        if stop_after_fail and not s.meets(slo.ttft_p95, slo.latency_p95, slo.max_backlog_growth):
            break
    return judge(runs, slo)


def sweep_sync(base: RunConfig, rates: list[float], slo: SLO, stop_after_fail: bool = True) -> SweepResult:
    return asyncio.run(sweep(base, rates, slo, stop_after_fail))
