#!/usr/bin/env python3
"""Real llama-server mixed prefill/decode load: warm decoders + one arriving prefill.

Measures per-request TTFT, inter-token latency (TPOT), total latency and groups
warm decoders vs the arriving prefill request. Used to compare the old
GGML_FA_MULTI_MAX_N=16 boundary with the extended fused path on the same build.
"""
import argparse, asyncio, json, statistics, time
import aiohttp

WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi "
         "omicron pi rho sigma tau upsilon phi chi psi omega ")

def filler(n_chars):
    n_chars = int(n_chars)
    return (WORDS * (n_chars // len(WORDS) + 2))[:n_chars]

async def stream_req(session, base, prompt, n_predict, tag, extra=None, ready_event=None, ready_tokens=8):
    t0 = time.perf_counter()
    first = None
    times = []
    text_chunks = 0
    body = {"prompt": prompt, "n_predict": n_predict, "temperature": 0, "stream": True}
    if extra:
        body.update(extra)
    async with session.post(base + "/completion", json=body) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if not payload or payload == "[DONE]":
                continue
            obj = json.loads(payload)
            now = time.perf_counter()
            if obj.get("content"):
                if first is None:
                    first = now
                times.append(now)
                if ready_event is not None and len(times) >= ready_tokens:
                    ready_event.set()
            if obj.get("stop"):
                break
    end = time.perf_counter()
    ttft_ms = (first - t0) * 1000.0 if first is not None else None
    tpot = [1000.0 * (times[i] - times[i-1]) for i in range(1, len(times))]
    total_ms = (end - t0) * 1000.0
    st = sorted(tpot)
    def q(qq): return st[min(len(st)-1, int(qq*(len(st)-1)))] if st else None
    return {
        "tag": tag, "ttft_ms": ttft_ms, "total_ms": total_ms,
        "n_chunks": len(times),
        "tpot_ms": tpot,
        "tpot_p50_ms": statistics.median(tpot) if tpot else None,
        "tpot_p95_ms": q(0.95),
        "itl_p95_ms": q(0.95),
        "itl_p99_ms": q(0.99),
        "itl_max_ms": max(tpot) if tpot else None,
        "itl_over_400": sum(1 for x in tpot if x > 400.0),
        "itl_over_1000": sum(1 for x in tpot if x > 1000.0),
        "slo_400_ok": (max(tpot) <= 400.0) if tpot else None,
        "gen_ms": (1000.0*(times[-1]-first)) if first is not None and len(times) > 1 else 0.0,
    }

async def run_rep(base, args, rep):
    nonce = f"probe-{time.time_ns()}-{rep} "
    warm_prompt = nonce + filler(args.warm_kchars * 1000)
    cold_prompt = nonce + "tool-return " + filler(args.cold_kchars * 1000)
    conn = aiohttp.TCPConnector(limit=args.warm + 4)
    async with aiohttp.ClientSession(connector=conn) as session:
        t_start = time.perf_counter()
        ready_events = [asyncio.Event() for _ in range(args.warm)]
        # capture how many warm chunks have arrived when each event fires, at cold launch time
        warms = [asyncio.create_task(stream_req(
            session, base, warm_prompt, args.warm_predict, f"warm-{i}",
            {"cache_prompt": False}, ready_event=ready_events[i], ready_tokens=args.ready_tokens)) for i in range(args.warm)]
        await asyncio.gather(*[ev.wait() for ev in ready_events])
        cold_launch_time = time.perf_counter()
        cold = asyncio.create_task(stream_req(
            session, base, cold_prompt, args.cold_predict, "cold",
            {"cache_prompt": False}))
        cold_res = await cold
        cold_done = time.perf_counter() - t_start
        warm_res = await asyncio.gather(*warms)
    return {"label": args.label, "rep": rep, "cold_done_s": cold_done,
            "cold_launch_s": cold_launch_time - t_start,
            "warm_ready_tokens": args.ready_tokens,
            "warm": warm_res, "cold": cold_res}

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8098")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--warm-kchars", type=float, default=5)
    ap.add_argument("--warm-predict", type=int, default=96)
    ap.add_argument("--ready-tokens", type=int, default=8)
    ap.add_argument("--cold-kchars", type=float, default=6)
    ap.add_argument("--cold-predict", type=int, default=1)
    ap.add_argument("--delay", type=float, default=0.8)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out = []
    for r in range(args.reps):
        res = await run_rep(args.base, args, r)
        out.append(res)
        warm_ttft = [w["ttft_ms"] for w in res["warm"]]
        warm_tpot = [w["tpot_p50_ms"] for w in res["warm"] if w["tpot_p50_ms"] is not None]
        print(json.dumps({
            "label": args.label, "rep": r,
            "warm_ttft_med_ms": statistics.median(warm_ttft),
            "warm_tpot_p50_ms": statistics.median(warm_tpot) if warm_tpot else None,
            "warm_itl_max_ms": max([w["itl_max_ms"] for w in res["warm"] if w["itl_max_ms"] is not None]),
            "warm_over_400": sum(w["itl_over_400"] for w in res["warm"]),
            "cold_ttft_ms": res["cold"]["ttft_ms"],
            "cold_total_ms": res["cold"]["total_ms"],
        }), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out, f, indent=2)

if __name__ == "__main__":
    asyncio.run(main())
