"""Quality checks to set beside the capacity numbers.

Capacity tells you whether a model is fast enough. It says nothing about whether
the bigger model is worth its hardware. This module answers that in two layers:

1. Deterministic checks. Each gold question lists facts the answer must contain
   and claims it must not make. Unanswerable questions must be declined. These
   checks are cheap, repeatable and need no judge.
2. A blind pairwise judge. A judge model sees two answers labelled only
   "Response 1" and "Response 2", never the model names. Every pair is judged
   twice with the order swapped. If the two verdicts disagree, the pair is
   scored a tie, which removes the judge's position bias from the result.

A judge model is a screening tool, not the final word. Treat its verdict as
the case for a blind human review, not a replacement for one.
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path

import aiohttp

ABSTAIN = "NOT_IN_DOCUMENTS"

ANSWER_SYSTEM = (
    "You answer questions about a private fund using only the documents provided. "
    "Be concise and include the specific figures and terms. "
    f"If the documents do not contain the answer, reply exactly {ABSTAIN} and nothing else."
)

JUDGE_SYSTEM = (
    "You compare two answers to a question about a private fund. You are given the "
    "source documents and a reference answer. Prefer the answer that is correct and "
    "complete against the documents; penalize invented facts more than omissions. "
    'Reply with JSON only: {"winner": "1" | "2" | "tie", "reason": "<one sentence>"}'
)


@dataclass
class GoldItem:
    id: str
    question: str
    reference: str
    must_include: list[str]
    must_not_include: list[str]
    answerable: bool


def load_gold(path: str | Path) -> list[GoldItem]:
    items = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            items.append(GoldItem(**json.loads(line)))
    return items


def check(answer: str, item: GoldItem) -> tuple[bool, list[str]]:
    """Deterministic pass/fail with the reasons for any failure."""
    text = (answer or "").strip()
    problems = []
    abstained = ABSTAIN in text
    if not item.answerable:
        if not abstained:
            problems.append("answered a question the documents do not cover")
        return (not problems, problems)
    if abstained:
        return (False, ["declined an answerable question"])
    for pattern in item.must_include:
        if not re.search(pattern, text, re.IGNORECASE):
            problems.append(f"missing: /{pattern}/")
    for pattern in item.must_not_include:
        if re.search(pattern, text, re.IGNORECASE):
            problems.append(f"contradicts source: /{pattern}/")
    return (not problems, problems)


async def chat(session: aiohttp.ClientSession, url: str, model: str, system: str, user: str,
               max_tokens: int = 400) -> str:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    async with session.post(url, json=body) as resp:
        resp.raise_for_status()
        data = await resp.json()
    return data["choices"][0]["message"]["content"] or ""


async def answer_all(url: str, model: str, corpus: str, items: list[GoldItem],
                     concurrency: int = 4, api_key: str | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    sem = asyncio.Semaphore(concurrency)
    async with aiohttp.ClientSession(headers=headers) as session:
        async def one(item: GoldItem):
            async with sem:
                user = f"Documents:\n\n{corpus}\n\nQuestion: {item.question}"
                return item.id, await chat(session, url, model, ANSWER_SYSTEM, user)
        pairs = await asyncio.gather(*(one(i) for i in items))
    return dict(pairs)


def parse_verdict(raw: str) -> str:
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    try:
        winner = str(json.loads(match.group(0))["winner"]).strip() if match else ""
    except (ValueError, KeyError, TypeError):
        winner = ""
    return winner if winner in ("1", "2", "tie") else "invalid"


async def judge_pairs(url: str, judge_model: str, corpus: str, items: list[GoldItem],
                      answers_a: dict[str, str], answers_b: dict[str, str],
                      concurrency: int = 4, api_key: str | None = None) -> list[dict]:
    """Judge A vs B on every item, in both orders. Returns one row per item."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    sem = asyncio.Semaphore(concurrency)

    def prompt(item: GoldItem, first: str, second: str) -> str:
        return (f"Documents:\n\n{corpus}\n\nQuestion: {item.question}\n\n"
                f"Reference answer: {item.reference}\n\n"
                f"Response 1:\n{first}\n\nResponse 2:\n{second}")

    async with aiohttp.ClientSession(headers=headers) as session:
        async def one(item: GoldItem) -> dict:
            a, b = answers_a.get(item.id, ""), answers_b.get(item.id, "")
            async with sem:
                v1 = parse_verdict(await chat(session, url, judge_model, JUDGE_SYSTEM, prompt(item, a, b), 200))
                v2 = parse_verdict(await chat(session, url, judge_model, JUDGE_SYSTEM, prompt(item, b, a), 200))
            # Map each verdict back to the model it favours.
            first = {"1": "A", "2": "B"}.get(v1, "tie")
            second = {"1": "B", "2": "A"}.get(v2, "tie")
            consistent = first == second
            return {"id": item.id, "order_ab": v1, "order_ba": v2,
                    "winner": first if consistent else "tie", "position_consistent": consistent}
        return list(await asyncio.gather(*(one(i) for i in items)))


def summarize_quality(items: list[GoldItem], answers: dict[str, str]) -> dict:
    rows = []
    for item in items:
        ok, problems = check(answers.get(item.id, ""), item)
        rows.append({"id": item.id, "pass": ok, "problems": problems, "answerable": item.answerable})
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    return {
        "pass_rate": sum(r["pass"] for r in rows) / len(rows) if rows else 0.0,
        "answerable_pass_rate": sum(r["pass"] for r in answerable) / len(answerable) if answerable else None,
        "abstention_rate": sum(r["pass"] for r in unanswerable) / len(unanswerable) if unanswerable else None,
        "rows": rows,
    }


def summarize_judgments(rows: list[dict]) -> dict:
    n = len(rows) or 1
    return {
        "a_wins": sum(r["winner"] == "A" for r in rows),
        "b_wins": sum(r["winner"] == "B" for r in rows),
        "ties": sum(r["winner"] == "tie" for r in rows),
        "position_consistency": sum(r["position_consistent"] for r in rows) / n,
    }
