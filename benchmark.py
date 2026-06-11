"""
benchmark.py — Compare round-robin vs consistent-hashing routing.

Sends 200 requests to the gateway:
  Phase 1: 100 requests with no X-Session-ID  → gateway uses round-robin
  Phase 2: 100 requests cycling 10 session IDs → gateway uses consistent hashing

Measures average latency + p95 for each phase and reads cache_hit_total
from /metrics to show the session-affinity benefit of consistent hashing.

Requires gateway.py to be running: python3 gateway.py
"""

import asyncio
import statistics
import time

import httpx
from typing import List, Optional

GATEWAY = "http://localhost:8000"
COMPLETIONS_URL = f"{GATEWAY}/v1/chat/completions"
METRICS_URL = f"{GATEWAY}/metrics"

CONCURRENCY = 3    # requests in flight at once (local Ollama — no rate limit)
NUM_REQUESTS = 30  # per phase
NUM_SESSIONS = 10  # distinct session IDs for the consistent-hashing phase

# Short prompt so the benchmark stays fast without sacrificing realism.
PAYLOAD = {
    "model": "llama3.2",
    "messages": [{"role": "user", "content": "Reply with one word only: hello"}],
    "stream": False,
    "max_tokens": 5,
}


async def send_one(client: httpx.AsyncClient, session_id: Optional[str]) -> float:
    """Send one request and return wall-clock latency in seconds."""
    headers = {"Content-Type": "application/json"}
    if session_id:
        headers["X-Session-ID"] = session_id

    t0 = time.perf_counter()
    r = await client.post(COMPLETIONS_URL, json=PAYLOAD, headers=headers)
    r.raise_for_status()
    return time.perf_counter() - t0


async def run_phase(
    client: httpx.AsyncClient,
    session_ids: List[Optional[str]],
    label: str,
) -> List[float]:
    """
    Run all requests for one phase with bounded concurrency.

    asyncio.Semaphore(CONCURRENCY) ensures at most CONCURRENCY requests are
    in flight at any moment — realistic load without overwhelming the gateway.
    """
    latencies: List[float] = []
    errors = 0
    sem = asyncio.Semaphore(CONCURRENCY)

    async def bounded(sid: Optional[str]) -> None:
        nonlocal errors
        async with sem:
            try:
                lat = await send_one(client, sid)
                latencies.append(lat)
            except Exception as e:
                errors += 1
                print(f"  [error] {e}")

    print(f"\n{label} ({len(session_ids)} requests, concurrency={CONCURRENCY}) ...")
    await asyncio.gather(*[asyncio.create_task(bounded(sid)) for sid in session_ids])

    if errors:
        print(f"  {errors} request(s) failed and were excluded from stats.")
    return latencies


def _sum_metric(metrics_text: str, metric_name: str) -> float:
    """Sum a Prometheus counter across all label combinations."""
    total = 0.0
    for line in metrics_text.splitlines():
        if line.startswith(f"{metric_name}{{"):
            try:
                total += float(line.split()[-1])
            except (ValueError, IndexError):
                pass
    return total


def print_table(
    rr: List[float],
    ch: List[float],
    cache_hits: int,
) -> None:
    if not rr or not ch:
        print("Not enough data to compare.")
        return

    rr_avg = statistics.mean(rr)
    ch_avg = statistics.mean(ch)
    rr_p95 = sorted(rr)[int(len(rr) * 0.95)]
    ch_p95 = sorted(ch)[int(len(ch) * 0.95)]
    delta_pct = (rr_avg - ch_avg) / rr_avg * 100

    w = 64
    sep = "─" * w
    print(f"\n{sep}")
    print(f"  {'Strategy':<22} {'n':>5}  {'avg (s)':>8}  {'p95 (s)':>8}  {'cache hits':>11}")
    print(sep)
    print(f"  {'Round-robin':<22} {len(rr):>5}  {rr_avg:>8.3f}  {rr_p95:>8.3f}  {'—':>11}")
    print(f"  {'Consistent hashing':<22} {len(ch):>5}  {ch_avg:>8.3f}  {ch_p95:>8.3f}  {cache_hits:>11}")
    print(sep)

    if delta_pct > 0:
        print(f"  Consistent hashing was {delta_pct:.1f}% faster on average.")
    elif delta_pct < 0:
        print(f"  Round-robin was {-delta_pct:.1f}% faster on average.")
    else:
        print("  No latency difference detected.")

    if cache_hits > 0:
        hit_rate = cache_hits / len(ch) * 100
        print(f"  Cache hit rate (phase 2): {hit_rate:.0f}%  "
              f"({cache_hits}/{len(ch)} requests hit the same worker as their session's first request)")
    print()


async def main() -> None:
    async with httpx.AsyncClient(timeout=60.0) as client:
        # Confirm gateway is reachable before starting.
        try:
            r = await client.get(f"{GATEWAY}/health")
            r.raise_for_status()
            workers = r.json().get("workers", [])
            print(f"Gateway up — workers: {workers}")
        except Exception as e:
            print(f"Gateway not reachable at {GATEWAY}: {e}")
            print("Start it first:  python3 gateway.py")
            return

        # Phase 1 — Round-robin: no session IDs, gateway distributes evenly.
        rr_sessions: List[Optional[str]] = [None] * NUM_REQUESTS
        rr_latencies = await run_phase(client, rr_sessions, "Phase 1 — Round-robin")

        # Snapshot cache_hit_total before phase 2 so we can compute the delta.
        metrics_before = (await client.get(METRICS_URL)).text
        hits_before = _sum_metric(metrics_before, "cache_hit_total")

        # Phase 2 — Consistent hashing: 10 sessions × 10 requests each.
        # "session-0" always routes to the same worker, so requests 2-10 for
        # each session are cache hits (session affinity is working).
        ch_sessions = [f"session-{i % NUM_SESSIONS}" for i in range(NUM_REQUESTS)]
        ch_latencies = await run_phase(client, ch_sessions, "Phase 2 — Consistent hashing")

        metrics_after = (await client.get(METRICS_URL)).text
        hits_after = _sum_metric(metrics_after, "cache_hit_total")
        cache_hits = int(hits_after - hits_before)

        print_table(rr_latencies, ch_latencies, cache_hits)


if __name__ == "__main__":
    asyncio.run(main())
