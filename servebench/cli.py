"""Command line: `python -m servebench sweep ...` and `python -m servebench quality ...`."""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
from dataclasses import asdict
from pathlib import Path

from .load import RunConfig
from .quality import answer_all, judge_pairs, load_gold, summarize_judgments, summarize_quality
from .sweep import SLO, sweep


def _fmt(v, unit="", digits=2):
    return "n/a" if v is None else f"{v:.{digits}f}{unit}"


def sweep_report(result, slo: SLO, peak_demand: float | None) -> str:
    lines = [
        "# Capacity sweep",
        "",
        f"SLO: p95 time to first token <= {slo.ttft_p95:g}s, p95 end-to-end <= {slo.latency_p95:g}s, "
        f"backlog growth <= {slo.max_backlog_growth}.",
        "",
        "| Offered (req/s) | Scheduled in window (req/s) | Departed (req/s) | TTFT p50 / p95 (s) | E2E p50 / p95 (s) | Backlog start to end | Client-limited | Errors | SLO |",
        "|---:|---:|---:|---|---|---|---|---|---|",
    ]
    for s in result.runs:
        ok = s.meets(slo.ttft_p95, slo.latency_p95, slo.max_backlog_growth)
        lines.append(
            f"| {s.offered_rate:g} | {s.scheduled_rate:.2f} | {s.departure_rps:.2f} | {_fmt(s.ttft_p50)} / {_fmt(s.ttft_p95)} | "
            f"{_fmt(s.latency_p50)} / {_fmt(s.latency_p95)} | {s.backlog_start} to {s.backlog_end} | "
            f"{'yes' if s.client_limited else 'no'} | {sum(s.errors.values()) or 0} | {'pass' if ok else 'fail'} |"
        )
    lines += ["", f"**Result:** {result.note}"]
    if result.capacity_rps is not None:
        kind = "at least" if result.is_floor else "about"
        lines.append(f"Capacity within SLO: {kind} {result.capacity_rps:.2f} req/s of measured departures.")
        if peak_demand:
            lines.append(f"Headroom over a peak demand of {peak_demand:g} req/s: {result.headroom(peak_demand):.1f}x.")
    return "\n".join(lines) + "\n"


def cmd_sweep(a: argparse.Namespace) -> None:
    prompts = [json.loads(l)["question"] for l in Path(a.prompts).read_text().splitlines() if l.strip()] \
        if a.prompts else RunConfig.__dataclass_fields__["prompts"].default_factory()
    base = RunConfig(url=a.url, model=a.model, rate=0, warmup=a.warmup, measure=a.measure,
                     cooldown=a.cooldown, max_tokens=a.max_tokens, prompts=prompts,
                     api_key=os.getenv(a.api_key_env) if a.api_key_env else None, seed=a.seed)
    slo = SLO(a.ttft_p95, a.latency_p95)
    result = asyncio.run(sweep(base, a.rates, slo))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.md").write_text(sweep_report(result, slo, a.peak_demand))
    with (out / "sweep.csv").open("w", newline="") as f:
        rows = [{**asdict(s), "backlog_delta": s.backlog_delta} for s in result.runs]
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print((out / "sweep.md").read_text())


def cmd_quality(a: argparse.Namespace) -> None:
    corpus = Path(a.corpus).read_text()
    items = load_gold(a.gold)
    key = os.getenv(a.api_key_env) if a.api_key_env else None
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    answers = {m: asyncio.run(answer_all(a.url, m, corpus, items, api_key=key)) for m in a.models}
    report = {"models": {}}
    lines = ["# Quality", "", "| Model | Overall pass | Answerable pass | Correct abstention |", "|---|---:|---:|---:|"]
    for m, ans in answers.items():
        q = summarize_quality(items, ans)
        report["models"][m] = q
        lines.append(f"| {m} | {q['pass_rate']:.0%} | {_fmt(q['answerable_pass_rate'] and q['answerable_pass_rate'] * 100, '%', 0)} "
                     f"| {_fmt(q['abstention_rate'] and q['abstention_rate'] * 100, '%', 0)} |")

    if a.judge_model and len(a.models) == 2:
        m_a, m_b = a.models
        rows = asyncio.run(judge_pairs(a.judge_url or a.url, a.judge_model, corpus, items,
                                       answers[m_a], answers[m_b], api_key=key))
        j = summarize_judgments(rows)
        report["judge"] = {"model": a.judge_model, "A": m_a, "B": m_b, **j, "rows": rows}
        lines += ["", f"## Blind pairwise judge ({a.judge_model})", "",
                  f"A = {m_a}, B = {m_b}. Each pair judged in both orders; disagreements count as ties.", "",
                  f"A wins {j['a_wins']}, B wins {j['b_wins']}, ties {j['ties']}. "
                  f"Position consistency: {j['position_consistency']:.0%}.",
                  "", "Low position consistency means the judge is reacting to order, not content. "
                  "Confirm any preference with a blind human review before spending on it."]

    (out / "quality.json").write_text(json.dumps({"answers": answers, **report}, indent=2))
    (out / "quality.md").write_text("\n".join(lines) + "\n")
    print((out / "quality.md").read_text())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="servebench", description="Capacity and quality benchmarks for self-hosted LLMs.")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sweep", help="Open-loop capacity sweep against an OpenAI-compatible endpoint.")
    s.add_argument("--url", required=True, help="e.g. http://localhost:8000/v1/chat/completions")
    s.add_argument("--model", required=True)
    s.add_argument("--rates", type=float, nargs="+", required=True, help="Offered loads to test, req/s.")
    s.add_argument("--ttft-p95", type=float, default=2.0)
    s.add_argument("--latency-p95", type=float, default=30.0)
    s.add_argument("--warmup", type=float, default=10.0)
    s.add_argument("--measure", type=float, default=60.0)
    s.add_argument("--cooldown", type=float, default=10.0)
    s.add_argument("--max-tokens", type=int, default=256)
    s.add_argument("--prompts", help="JSONL with a 'question' field to use as prompts.")
    s.add_argument("--peak-demand", type=float, help="Expected peak req/s, to report headroom.")
    s.add_argument("--api-key-env", help="Name of the environment variable holding an API key.")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="results")
    s.set_defaults(func=cmd_sweep)

    q = sub.add_parser("quality", help="Gold-set checks and an optional blind pairwise judge.")
    q.add_argument("--url", required=True)
    q.add_argument("--models", nargs="+", required=True, help="One model, or two to compare (A then B).")
    q.add_argument("--corpus", default="data/corpus.md")
    q.add_argument("--gold", default="data/gold.jsonl")
    q.add_argument("--judge-model")
    q.add_argument("--judge-url")
    q.add_argument("--api-key-env")
    q.add_argument("--out", default="results")
    q.set_defaults(func=cmd_quality)

    a = p.parse_args(argv)
    a.func(a)
