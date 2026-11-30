# llm-serving-bench

Answer two questions before you buy GPUs for a self-hosted LLM:

1. **Capacity.** How many requests per second can this model on this box serve while staying inside a latency SLO, and how much headroom is that over real demand?
2. **Quality.** Is the bigger model better enough to justify its hardware?

It works against any OpenAI-compatible endpoint (vLLM, Ollama, TGI, llama.cpp server, hosted APIs) and runs without a GPU against an included mock server.

## Why it exists

I built the first version while sizing hardware for a self-hosted knowledge assistant at a private capital firm, where investor data cannot go to a third-party AI provider. The obvious benchmarks gave confident numbers that were wrong. The fixed version turned a "we need the bigger server" assumption into a narrower question: capacity was not the constraint, so the upgrade had to be justified on answer quality alone. This repo is a clean-room rewrite of that method with synthetic data.

## What it measures, and the mistakes it avoids

**Open-loop load.** Requests arrive on a Poisson schedule that never waits for earlier replies, the way real users arrive. A closed-loop test (N workers that each wait for their last answer) slows down when the server slows down, so it can never show a queue forming.

**Throughput at departure.** A request counts only if it finished inside the measurement window. The tempting alternative, "sent in the window and eventually succeeded," tracks the offered load even while the queue grows without bound. Both are recorded; departure is the headline.

**Backlog, measured directly.** In-flight requests are counted at the start and end of the window, including warm-up requests still running. If the backlog grows, the server is not keeping up, whatever the throughput says.

**The client is tested too.** Every request records when it was scheduled and when it actually left. If requests left late or fewer left than were scheduled, the client was the bottleneck and the result is reported as a **floor**, not the server's ceiling. My first probe had exactly this bug: a thread-pool client capped the load, and the "server ceiling" it reported was really the client's.

**Ceiling or floor, stated explicitly.** A sweep reports a ceiling only when a higher rate actually broke the SLO with an unconstrained client. Otherwise it says the number is a floor and what to do about it.

**Quality in two layers.**

- *Deterministic gold-set checks.* Each question lists facts the answer must contain and claims it must not make, and some questions are deliberately unanswerable: the model passes only by declining. No judge needed, fully repeatable.
- *A blind pairwise judge.* A judge model compares two answers labelled "Response 1" and "Response 2," never the model names. Every pair is judged twice with the order swapped, and disagreements count as ties. That removes the judge's position bias, and the position-consistency rate tells you how far to trust the judge at all. The judge screens; a blind human review decides.

## Quick start

```bash
pip install -r requirements.txt

# Terminal 1: a fake server with 4 slots and ~6.7 req/s of true capacity
python -m servebench.mockserver --port 8099

# Terminal 2: step the load up until the SLO breaks
python -m servebench sweep \
  --url http://127.0.0.1:8099/v1/chat/completions --model mock \
  --rates 2 4 6 8 12 --ttft-p95 1.0 --latency-p95 2.0 \
  --warmup 3 --measure 20 --cooldown 2 --max-tokens 20 \
  --prompts data/gold.jsonl --peak-demand 0.5 --out results

# Quality: two models, plus a blind judge
python -m servebench quality \
  --url http://127.0.0.1:8099/v1/chat/completions \
  --models mock-a mock-b --judge-model mock-judge --out results
```

Against a real server, point `--url` at its `/v1/chat/completions` route and pass `--api-key-env` with the name of the environment variable that holds the key, if one is needed. Use a measurement window of at least 60 seconds for real hardware.

### Sample output (mock server)

From [`examples/mock-run/sweep.md`](examples/mock-run/sweep.md). These numbers come from the mock, not a GPU.

| Offered (req/s) | Scheduled in window (req/s) | Departed (req/s) | TTFT p50 / p95 (s) | E2E p50 / p95 (s) | Backlog start to end | Client-limited | Errors | SLO |
|---:|---:|---:|---|---|---|---|---|---|
| 2 | 1.60 | 1.60 | 0.20 / 0.20 | 0.61 / 0.61 | 2 to 2 | no | 0 | pass |
| 4 | 3.45 | 3.45 | 0.20 / 0.33 | 0.61 / 0.74 | 2 to 2 | no | 0 | pass |
| 6 | 5.10 | 4.95 | 0.20 / 0.68 | 0.61 / 1.09 | 3 to 6 | no | 0 | fail |

At 6 req/s the latencies still look acceptable, but the backlog doubled during the window: the queue is growing and latency would keep climbing in a longer run. A throughput-only view would have called this a pass.

The mock's judge always prefers "Response 1." Judged in both orders, all 15 pairs come out as ties with 0% position consistency, which is the correct reading of a judge that is reacting to order rather than content ([`examples/mock-run/quality.md`](examples/mock-run/quality.md)).

## Lessons from real hardware

- **Serial serving hides capacity.** Ollama with `OLLAMA_NUM_PARALLEL=1` handles one request at a time, so time to first token grows with every concurrent user. In my tests, serial Ollama broke a 2-second time-to-first-token target at five concurrent users on a card where vLLM held it. Test the serving stack, not just the GPU.
- **Background jobs need a concurrency cap.** Batch work (indexing, summarization) on the same server as interactive chat can push interactive time to first token past the SLO. In one synthetic test, a global cap on batch concurrency protected interactive latency; priority scheduling mattered less and depended on the workload.
- **Separate the capacity question from the quality question.** When a smaller box already meets demand with headroom, "do we need the bigger server" stops being a capacity question. Only a blind quality comparison can justify it.
- **Write down what each number proves.** Every figure in a capacity report should say whether it is a ceiling, a floor, or a single observation, and on which probe version. Numbers from a buggy probe stay in the record, labelled as such, rather than being quietly replaced.

## Layout

| Path | Purpose |
|------|---------|
| `servebench/load.py` | Open-loop Poisson load generator with full per-request timestamps |
| `servebench/metrics.py` | Departure throughput, backlog, percentiles, client-limit detection |
| `servebench/sweep.py` | Rate sweep and the ceiling-or-floor verdict |
| `servebench/quality.py` | Gold-set checks and the order-swapped blind judge |
| `servebench/mockserver.py` | Fixed-capacity OpenAI-compatible mock with a deliberately biased judge |
| `servebench/cli.py` | `sweep` and `quality` commands, Markdown and CSV/JSON reports |
| `data/corpus.md`, `data/gold.jsonl` | A fictional fund's documents and 15 gold questions, 3 of them unanswerable |
| `tests/` | Unit tests plus end-to-end runs against the mock (`pytest -q`, about 20 s) |

## Limits

- Output is counted in streamed chunks, which most servers emit one token at a time but some batch.
- One prompt mix per run. Real traffic mixes short questions with long document summaries; run sweeps per workload.
- The gold set is small and synthetic. It shows the method; a real evaluation needs questions drawn from your own documents.

## License

[MIT](LICENSE)
