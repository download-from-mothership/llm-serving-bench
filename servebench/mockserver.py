"""A fake OpenAI-compatible server for running the harness without a GPU.

It models a server with a fixed number of concurrent slots. Each request waits
for a free slot, spends `prefill` seconds before its first token, then emits
`tokens` chunks at `per_token` seconds each. With slots=4, prefill=0.2,
tokens=20 and per_token=0.02, one slot serves about 1.67 req/s, so the server's
true capacity is about 6.7 req/s. The harness should find a knee near that.

The judge endpoint always prefers "Response 1", which is a pure position bias.
The quality module should score every such pair as a tie.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time

from aiohttp import web


def make_app(slots: int = 4, prefill: float = 0.2, tokens: int = 20, per_token: float = 0.02) -> web.Application:
    sem = asyncio.Semaphore(slots)

    async def completions(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        system = next((m["content"] for m in body.get("messages", []) if m.get("role") == "system"), "")
        if not body.get("stream"):
            if "compare two answers" in system:
                text = json.dumps({"winner": "1", "reason": "Always picks the first response."})
            else:
                text = "This is a mock answer."
            return web.json_response({"choices": [{"message": {"role": "assistant", "content": text}}]})

        async with sem:
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(request)
            await asyncio.sleep(prefill)
            for i in range(tokens):
                chunk = {"id": "mock", "created": int(time.time()),
                         "choices": [{"index": 0, "delta": {"content": f"tok{i} "}}]}
                await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
                await asyncio.sleep(per_token)
            await resp.write(b"data: [DONE]\n\n")
            await resp.write_eof()
            return resp

    app = web.Application()
    app.router.add_post("/v1/chat/completions", completions)
    return app


def main() -> None:
    p = argparse.ArgumentParser(description="Mock OpenAI-compatible server with fixed capacity.")
    p.add_argument("--port", type=int, default=8099)
    p.add_argument("--slots", type=int, default=4)
    p.add_argument("--prefill", type=float, default=0.2)
    p.add_argument("--tokens", type=int, default=20)
    p.add_argument("--per-token", type=float, default=0.02)
    a = p.parse_args()
    web.run_app(make_app(a.slots, a.prefill, a.tokens, a.per_token), port=a.port)


if __name__ == "__main__":
    main()
