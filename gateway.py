"""
gateway.py — LLM inference gateway with consistent hashing.

Sits in front of 3 local Ollama instances and routes each request so the
same session always lands on the same worker.  This keeps the model's KV
cache warm for returning sessions, reducing latency on subsequent turns.

Run:  python3 gateway.py
Then: curl http://localhost:8000/health
"""

import asyncio
import bisect
import hashlib
import json
import os
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Dict, List, Optional

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel


# --- Configuration ------------------------------------------------------------

MODEL = "llama3.2"
PORT = 8000


# --- Consistent Hash Ring -----------------------------------------------------

class ConsistentHashRing:
    """
    Maps arbitrary string keys to a fixed set of worker nodes.

    The core idea: instead of key % num_workers (which reassigns all keys
    when workers change), we place workers at multiple positions on a large
    circular number line — the "ring" — then assign each key to the nearest
    clockwise worker position.

    Adding or removing a worker only disrupts the keys that were pointing at
    that worker's positions.  Every other key is unaffected.
    """

    def __init__(self, nodes: List[str], replicas: int = 150) -> None:
        # replicas = virtual nodes per worker.
        # 150 is the default used by Ketama (the reference implementation).
        # With 3 workers × 150 replicas = 450 positions spread around the ring.
        # More replicas → more even load distribution, slightly more memory.
        self.replicas = replicas

        # ring: maps each integer position on the ring to its owner worker ID.
        # One real worker owns many positions (the virtual nodes).
        self.ring: Dict[int, str] = {}

        # sorted_keys: the ring positions in ascending order.
        # Kept sorted so we can use bisect for O(log n) lookups.
        self.sorted_keys: List[int] = []

        for node in nodes:
            self.add_node(node)

    def _hash(self, key: str) -> int:
        # MD5 gives 128 bits of output with excellent distribution across the
        # integer space — ideal for spreading virtual nodes evenly.
        # We don't need cryptographic security, just good bit distribution.
        # hexdigest() returns a 32-character hex string;
        # int(..., 16) converts that hex string into a Python integer.
        return int(hashlib.md5(key.encode()).hexdigest(), 16)

    def add_node(self, node: str) -> None:
        for i in range(self.replicas):
            # Build a unique key for this virtual node: "worker-0:0",
            # "worker-0:1", … , "worker-0:149".  Each hashes to a different
            # position, distributing this worker's territory around the ring.
            h = self._hash(f"{node}:{i}")

            # Map this position to the worker.
            self.ring[h] = node

            # Insert into sorted_keys while keeping the list sorted.
            # bisect.insort does a binary search to find the right spot —
            # O(log n) search but O(n) list insertion (unavoidable for a list).
            # Fine in practice because the ring is small (≤ ~500 entries).
            bisect.insort(self.sorted_keys, h)

    def remove_node(self, node: str) -> None:
        # Remove all virtual nodes for this worker.
        # The only sessions disrupted are those that were mapped to one of
        # this worker's positions — they rehash to the next clockwise node.
        # All other sessions continue mapping to their original workers.
        for i in range(self.replicas):
            h = self._hash(f"{node}:{i}")
            del self.ring[h]
            self.sorted_keys.remove(h)

    def get_node(self, key: str) -> str:
        if not self.ring:
            raise ValueError("Hash ring is empty — no workers available")

        h = self._hash(key)

        # bisect_right(sorted_keys, h) returns the index of the first position
        # in the list that is strictly greater than h.
        # That is the first virtual node "clockwise" from our key's position.
        idx = bisect.bisect_right(self.sorted_keys, h)

        # Wrap around: if h is larger than every position in the ring, the
        # "next clockwise" node is the very first one (the ring is circular).
        if idx == len(self.sorted_keys):
            idx = 0

        # Return the worker ID that owns this position.
        return self.ring[self.sorted_keys[idx]]


# --- Workers ------------------------------------------------------------------
# Three local Ollama instances on different ports, each acting as a separate
# worker.  In a real deployment these would be separate machines.
# A single shared httpx.AsyncClient handles all outbound requests — httpx
# manages a connection pool per host automatically.

WORKER_URLS: Dict[str, str] = {
    "worker-0": "http://127.0.0.1:11434",
    "worker-1": "http://127.0.0.1:11435",
    "worker-2": "http://127.0.0.1:11436",
}

# Initialised in the lifespan context so it is properly closed on shutdown.
http_client: Optional[httpx.AsyncClient] = None

ring = ConsistentHashRing(list(WORKER_URLS.keys()))
_worker_ids = list(WORKER_URLS.keys())


# --- Prometheus metrics -------------------------------------------------------

request_count = Counter(
    "request_count_total",
    "Total requests handled, labelled by worker",
    ["worker"],
)
ttft_histogram = Histogram(
    "time_to_first_token_seconds",
    "Time from request receipt to first token, by worker",
    ["worker"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
)
active_sessions_gauge = Gauge(
    "active_sessions",
    "Unique sessions currently assigned to each worker",
    ["worker"],
)
cache_hit_total = Counter(
    "cache_hit_total",
    "Requests where the session was routed to the same worker as its previous request",
    ["worker"],
)

# Pre-create label series so all workers appear in /metrics from startup,
# even before any traffic arrives.
for _w in WORKER_URLS:
    active_sessions_gauge.labels(worker=_w).set(0)


# --- Session tracking ---------------------------------------------------------

# session_map: session_id → worker_id of the worker that last handled it.
# Used to detect cache hits and maintain the active_sessions gauge.
session_map: dict[str, str] = {}

# Round-robin counter for requests without an X-Session-ID header.
# asyncio is single-threaded so a plain int is safe without a lock.
_rr_counter = 0


def _pick_worker(session_id: Optional[str]) -> str:
    """Choose which worker should handle this request."""
    global _rr_counter
    if session_id:
        # Consistent hashing: same session_id always resolves to the same worker.
        return ring.get_node(session_id)
    # No session ID: fall back to round-robin so load is distributed evenly.
    worker = _worker_ids[_rr_counter % len(_worker_ids)]
    _rr_counter += 1
    return worker


def _update_session_metrics(session_id: Optional[str], worker_id: str) -> None:
    """Detect cache hits and keep active_sessions gauge accurate."""
    if session_id is None:
        return

    prev = session_map.get(session_id)

    if prev == worker_id:
        # Session returned to the same worker → the worker's KV cache is warm.
        cache_hit_total.labels(worker=worker_id).inc()

    if prev != worker_id:
        # First visit, or worker changed (e.g. after node removal).
        # Update the map and recalculate the gauge from scratch to stay accurate.
        session_map[session_id] = worker_id
        counts: dict[str, int] = defaultdict(int)
        for w in session_map.values():
            counts[w] += 1
        for w in WORKER_URLS:
            active_sessions_gauge.labels(worker=w).set(counts[w])


# --- Request / Response models ------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = MODEL
    messages: List[ChatMessage]
    stream: bool = True
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


# --- Ollama payload builder ---------------------------------------------------

def _ollama_payload(body: "ChatRequest", messages: List[dict]) -> dict:
    """Build the JSON body for Ollama's /api/chat endpoint.

    Ollama uses a different parameter shape from OpenAI:
    - top-level: model, messages, stream
    - inside "options": temperature, num_predict (= max_tokens)
    """
    payload: Dict = {"model": body.model, "messages": messages, "stream": body.stream}
    opts: Dict = {}
    if body.temperature is not None:
        opts["temperature"] = body.temperature
    if body.max_tokens is not None:
        opts["num_predict"] = body.max_tokens
    if opts:
        payload["options"] = opts
    return payload


# --- FastAPI ------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Create the shared HTTP client on startup and close it cleanly on shutdown.
    # Using a single client across all workers lets httpx reuse TCP connections
    # (one pool per host), which is faster than opening a new connection per request.
    global http_client
    http_client = httpx.AsyncClient(timeout=60.0)
    yield
    await http_client.aclose()


app = FastAPI(title="LLM Inference Gateway", lifespan=lifespan)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request, body: ChatRequest):
    session_id = request.headers.get("X-Session-ID")
    worker_id = _pick_worker(session_id)

    request_count.labels(worker=worker_id).inc()
    _update_session_metrics(session_id, worker_id)

    messages = [m.model_dump() for m in body.messages]
    url = f"{WORKER_URLS[worker_id]}/api/chat"

    if body.stream:
        return StreamingResponse(
            _stream_response(worker_id, url, body, messages),
            media_type="text/event-stream",
            headers={"X-Worker-ID": worker_id},
        )

    # Non-streaming path: TTFT = total response time (no partial delivery).
    try:
        t0 = time.perf_counter()
        resp = await http_client.post(url, json=_ollama_payload(body, messages))
        resp.raise_for_status()
        ttft_histogram.labels(worker=worker_id).observe(time.perf_counter() - t0)
    except httpx.HTTPStatusError as e:
        return JSONResponse(
            status_code=e.response.status_code,
            content={"error": str(e)},
            headers={"X-Worker-ID": worker_id},
        )
    except httpx.RequestError as e:
        return JSONResponse(
            status_code=502,
            content={"error": f"Worker unreachable: {e}"},
            headers={"X-Worker-ID": worker_id},
        )

    data = resp.json()
    data["_worker"] = worker_id
    return JSONResponse(content=data, headers={"X-Worker-ID": worker_id})


async def _stream_response(
    worker_id: str,
    url: str,
    body: ChatRequest,
    messages: List[dict],
) -> AsyncGenerator[str, None]:
    """Stream newline-delimited JSON from Ollama, forwarded as SSE.

    Ollama's streaming format: one JSON object per line, each representing
    one token.  The final object has "done": true.
    We wrap each line in the SSE envelope ("data: ...\n\n") so browser
    clients and httpx streaming consumers can parse it correctly.
    """
    t0 = time.perf_counter()
    first = True

    async with http_client.stream("POST", url,
                                   json=_ollama_payload(body, messages)) as resp:
        async for line in resp.aiter_lines():
            if not line:
                continue

            if first:
                # TTFT: time from gateway receiving the request to the moment
                # the first token line arrives from the Ollama worker.
                ttft_histogram.labels(worker=worker_id).observe(
                    time.perf_counter() - t0
                )
                first = False

            # Pass the raw JSON line through as an SSE event.
            yield f"data: {line}\n\n"

            # Ollama sets "done": true on the final chunk — stop iterating.
            if json.loads(line).get("done"):
                break

    yield "data: [DONE]\n\n"


@app.get("/metrics")
async def metrics():
    """Prometheus scrape endpoint — returns all metrics in text format."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
async def health():
    """Ping each Ollama worker's /api/tags endpoint to check liveness."""
    statuses: Dict[str, str] = {}
    for worker_id, url in WORKER_URLS.items():
        try:
            r = await http_client.get(f"{url}/api/tags", timeout=2.0)
            statuses[worker_id] = "up" if r.status_code == 200 else "down"
        except Exception:
            statuses[worker_id] = "down"
    return {"status": "ok", "workers": statuses}


# --- Entry point --------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
