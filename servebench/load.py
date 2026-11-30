"""Open-loop load probe for OpenAI-compatible streaming chat endpoints.

Requests are launched on a Poisson schedule that does not wait for earlier
requests to finish (open loop). That is how real users arrive, and it is the
only way to see a queue build up. A closed-loop test (N workers, each waiting
for its last reply) slows itself down as the server slows down, so it can never
show overload.

The run has three phases: warm-up, a measurement window, and cool-down. Only
the measurement window is scored, so start-up effects and the drain at the end
do not distort the numbers.
"""
from __future__ import annotations

import asyncio
import json
import random
import resource
import time
from dataclasses import dataclass, field, asdict

import aiohttp


@dataclass
class Record:
    """One request, with every timestamp as seconds from the start of the run."""

    scheduled: float
    dispatched: float | None = None
    first_token: float | None = None
    done: float | None = None
    output_chunks: int = 0
    status: str = "pending"
    error: str | None = None

    @property
    def ttft(self) -> float | None:
        if self.dispatched is None or self.first_token is None:
            return None
        return self.first_token - self.dispatched

    @property
    def latency(self) -> float | None:
        if self.dispatched is None or self.done is None:
            return None
        return self.done - self.dispatched

    @property
    def dispatch_lag(self) -> float | None:
        if self.dispatched is None:
            return None
        return self.dispatched - self.scheduled


@dataclass
class RunConfig:
    url: str
    model: str
    rate: float  # offered load, requests per second
    warmup: float = 10.0
    measure: float = 60.0
    cooldown: float = 10.0
    max_tokens: int = 256
    prompts: list[str] = field(default_factory=lambda: ["Summarize the benefits of open-loop load testing."])
    api_key: str | None = None
    seed: int = 0
    timeout: float = 300.0


def raise_fd_limit() -> int:
    """Raise the open-file limit so the client, not the server, is never the bottleneck."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = hard if hard != resource.RLIM_INFINITY else 65536
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        return target
    except (ValueError, OSError):
        return soft


def poisson_schedule(rate: float, duration: float, rng: random.Random) -> list[float]:
    """Arrival offsets in [0, duration) with exponential gaps at the given rate."""
    t, out = 0.0, []
    while True:
        t += rng.expovariate(rate)
        if t >= duration:
            return out
        out.append(t)


async def _one(session: aiohttp.ClientSession, cfg: RunConfig, prompt: str, rec: Record, t0: float) -> None:
    rec.dispatched = time.perf_counter() - t0
    body = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": cfg.max_tokens,
        "stream": True,
    }
    try:
        async with session.post(cfg.url, json=body) as resp:
            if resp.status != 200:
                rec.status = f"http{resp.status}"
                rec.error = (await resp.text())[:200]
                rec.done = time.perf_counter() - t0
                return
            async for raw in resp.content:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                choices = chunk.get("choices") or []
                if choices and (choices[0].get("delta") or {}).get("content"):
                    if rec.first_token is None:
                        rec.first_token = time.perf_counter() - t0
                    rec.output_chunks += 1
        rec.status = "ok"
    except Exception as exc:  # keep the real error so client limits are not mistaken for server overload
        rec.status = "error"
        rec.error = f"{type(exc).__name__}: {exc!r}"[:200]
    rec.done = time.perf_counter() - t0


async def run(cfg: RunConfig) -> list[Record]:
    """Run one open-loop probe at a fixed offered rate and return every request record."""
    rng = random.Random(cfg.seed)
    total = cfg.warmup + cfg.measure + cfg.cooldown
    schedule = poisson_schedule(cfg.rate, total, rng)
    records = [Record(scheduled=s) for s in schedule]

    fd_limit = raise_fd_limit()
    connector = aiohttp.TCPConnector(limit=max(1, fd_limit - 64))
    headers = {"Authorization": f"Bearer {cfg.api_key}"} if cfg.api_key else {}
    timeout = aiohttp.ClientTimeout(total=cfg.timeout)

    async with aiohttp.ClientSession(connector=connector, headers=headers, timeout=timeout) as session:
        t0 = time.perf_counter()
        tasks = []
        for i, rec in enumerate(records):
            delay = rec.scheduled - (time.perf_counter() - t0)
            if delay > 0:
                await asyncio.sleep(delay)
            prompt = cfg.prompts[i % len(cfg.prompts)]
            tasks.append(asyncio.create_task(_one(session, cfg, prompt, rec, t0)))
        await asyncio.gather(*tasks)
    return records


def to_rows(records: list[Record]) -> list[dict]:
    rows = []
    for r in records:
        row = asdict(r)
        row.update(ttft=r.ttft, latency=r.latency, dispatch_lag=r.dispatch_lag)
        rows.append(row)
    return rows
