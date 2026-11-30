from servebench.load import Record, poisson_schedule
from servebench.metrics import in_flight_at, summarize
from servebench.sweep import SLO, judge
import random


def rec(sched, disp, first, done, status="ok"):
    return Record(scheduled=sched, dispatched=disp, first_token=first, done=done, status=status)


def test_departure_throughput_ignores_requests_finishing_after_window():
    # 10 requests sent in a 10 s window; only 4 finish inside it.
    records = [rec(i, i, i + 0.1, i + 0.5) for i in range(4)]
    records += [rec(i, i, i + 0.1, 20.0) for i in range(4, 10)]
    s = summarize(records, offered_rate=1.0, window=(0.0, 10.0))
    assert s.departure_rps == 0.4
    assert s.eventual_success_rps == 1.0  # the misleading number, still reported
    assert s.backlog_end > s.backlog_start


def test_backlog_counts_warmup_requests_still_running():
    records = [rec(-1, -1, None, None, "pending"), rec(1, 1, 1.1, 1.5)]
    assert in_flight_at(records, 0.0) == 1


def test_client_limit_flagged_on_dispatch_lag():
    records = [rec(i, i + 0.5, i + 0.6, i + 1.0) for i in range(10)]
    s = summarize(records, offered_rate=1.0, window=(0.0, 10.0))
    assert s.client_limited


def test_not_client_limited_when_on_schedule():
    records = [rec(i, i + 0.001, i + 0.1, i + 0.5) for i in range(10)]
    s = summarize(records, offered_rate=1.0, window=(0.0, 10.0))
    assert not s.client_limited


def test_poisson_schedule_rate_is_close_to_nominal():
    sched = poisson_schedule(20.0, 100.0, random.Random(1))
    assert 1800 < len(sched) < 2200
    assert all(0 <= t < 100 for t in sched)


def _summary(rate, ok=True, client_limited=False):
    lat = 0.5 if ok else 99.0
    records = [rec(i / rate, i / rate, i / rate + 0.1, i / rate + lat) for i in range(int(rate * 10))]
    s = summarize(records, offered_rate=rate, window=(0.0, 10.0))
    s.client_limited = client_limited
    return s


def test_judge_reports_ceiling_when_a_rate_fails():
    result = judge([_summary(1), _summary(2), _summary(4, ok=False)], SLO(2.0, 30.0))
    assert not result.is_floor
    assert "broke at 4" in result.note


def test_judge_reports_floor_when_client_limited():
    result = judge([_summary(1), _summary(2, client_limited=True)], SLO(2.0, 30.0))
    assert result.is_floor


def test_judge_reports_floor_when_nothing_failed():
    result = judge([_summary(1), _summary(2)], SLO(2.0, 30.0))
    assert result.is_floor and "Extend the sweep" in result.note
