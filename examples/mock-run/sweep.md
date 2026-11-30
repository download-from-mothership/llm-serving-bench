# Capacity sweep

SLO: p95 time to first token <= 1s, p95 end-to-end <= 2s, backlog growth <= 2.

| Offered (req/s) | Scheduled in window (req/s) | Departed (req/s) | TTFT p50 / p95 (s) | E2E p50 / p95 (s) | Backlog start to end | Client-limited | Errors | SLO |
|---:|---:|---:|---|---|---|---|---|---|
| 2 | 1.60 | 1.60 | 0.20 / 0.20 | 0.61 / 0.61 | 2 to 2 | no | 0 | pass |
| 4 | 3.45 | 3.45 | 0.20 / 0.33 | 0.61 / 0.74 | 2 to 2 | no | 0 | pass |
| 6 | 5.10 | 4.95 | 0.20 / 0.68 | 0.61 / 1.09 | 3 to 6 | no | 0 | fail |

**Result:** SLO held at 4 req/s and broke at 6 req/s.
Capacity within SLO: about 3.45 req/s of measured departures.
Headroom over a peak demand of 0.5 req/s: 6.9x.
