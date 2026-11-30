"""Runs the real harness against the mock server: no GPU, a few seconds."""
import asyncio
import socket
from pathlib import Path

from aiohttp import web

from servebench.load import RunConfig
from servebench.mockserver import make_app
from servebench.quality import judge_pairs, load_gold, summarize_judgments
from servebench.sweep import SLO, sweep

DATA = Path(__file__).resolve().parent.parent / "data"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def with_mock(coro_fn, **mock):
    port = free_port()
    runner = web.AppRunner(make_app(**mock))
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    try:
        return await coro_fn(f"http://127.0.0.1:{port}/v1/chat/completions")
    finally:
        await runner.cleanup()


def test_sweep_finds_the_knee_of_a_fixed_capacity_server():
    # 2 slots x (0.1 s prefill + 10 x 0.01 s) = about 10 req/s of true capacity.
    async def go(url):
        base = RunConfig(url=url, model="mock", rate=0, warmup=1, measure=4, cooldown=1, max_tokens=10)
        return await sweep(base, [2, 4, 20], SLO(ttft_p95=1.0, latency_p95=2.0))

    result = asyncio.run(with_mock(go, slots=2, prefill=0.1, tokens=10, per_token=0.01))
    by_rate = {s.offered_rate: s for s in result.runs}
    assert by_rate[2].meets(1.0, 2.0)
    assert not by_rate[20].meets(1.0, 2.0)          # 2x over capacity: queue grows
    assert by_rate[20].backlog_delta > 2
    assert result.capacity_rps is not None and not result.is_floor


def test_position_biased_judge_is_neutralized():
    items = load_gold(DATA / "gold.jsonl")[:4]
    answers = {i.id: "answer" for i in items}

    async def go(url):
        return await judge_pairs(url, "mock-judge", "docs", items, answers, answers)

    rows = asyncio.run(with_mock(go))
    s = summarize_judgments(rows)
    assert s["ties"] == len(items) and s["position_consistency"] == 0.0
