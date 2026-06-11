"""
gateway.py — LLM inference gateway with consistent-hash routing.

Routes each session to a fixed Ollama worker so the model's KV cache
stays warm for repeat requests, reducing latency on subsequent turns.
"""

import bisect
import hashlib
import json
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


MODEL = "llama3.2"
PORT = 8000


class ConsistentHashRing:
    """
    Maps session keys to workers by placing each worker at multiple points
    on a circular integer space. Adding/removing a worker only disrupts keys
    that were pointing at that worker's positions — all others are stable.
    """

    def __init__(self, nodes: List[str], replicas: int = 150) -> None:
        # 150 virtual nodes per worker (the Ketama default) gives even
        # distribution with 3 workers without measurable memory cost.
        self.replicas = replicas
        self.ring: Dict[int, str] = {}
        self.sorted_keys: List[int] = []
        for node in nodes:
            self.add_node(node)

    def _hash(self, key: str) -> int:
        return int(hashlib.md5(key.encode()).hexdigest(), 16)

    def add_node(self, node: str) -> None:
        for i in range(self.replicas):
            h = self._hash(f"{node}:{i}")
            self.ring[h] = node
            bisect.insort(self.sorted_keys, h)

    def remove_node(self, node: str) -> None:
        for i in range(self.replicas):
            h = self._hash(f"{node}:{i}")
            del self.ring[h]
            self.sorted_keys.remove(h)

    def get_node(self, key: str) -> str:
        if not self.ring:
            raise ValueError("Hash ring is empty — no workers available")
        h = self._hash(key)
        idx = bisect.bisect_right(self.sorted_keys, h) % len(self.sorted_keys)
        return self.ring[self.sorted_keys[idx]]


# Three local Ollama instances on different ports. A single shared httpx client
# handles all outbound requests — httpx maintains one connection pool per host.
WORKER_URLS: Dict[str, str] = {
    "worker-0": "http://127.0.0.1:11434",
    "worker-1": "http://127.0.0.1:11435",
    "worker-2": "http://127.0.0.1:11436",
}

http_client: Optional[httpx.AsyncClient] = None
ring = ConsistentHashRing(list(WORKER_URLS.keys()))
_worker_ids = list(WORKER_URLS.keys())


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
    "Requests where the session routed to the same worker as its previous request",
    ["worker"],
)

# Pre-create label series so all workers appear in /metrics before any traffic.
for _w in WORKER_URLS:
    active_sessions_gauge.labels(worker=_w).set(0)


# session_id → last worker that handled it; used for cache-hit detection.
session_map: Dict[str, str] = {}
_rr_counter = 0


def _pick_worker(session_id: Optional[str]) -> str:
    global _rr_counter
    if session_id:
        return ring.get_node(session_id)
    # Round-robin when there's no session ID so load distributes evenly.
    worker = _worker_ids[_rr_counter % len(_worker_ids)]
    _rr_counter += 1
    return worker


def _update_session_metrics(session_id: Optional[str], worker_id: str) -> None:
    if session_id is None:
        return
    prev = session_map.get(session_id)
    if prev == worker_id:
        cache_hit_total.labels(worker=worker_id).inc()
    if prev != worker_id:
        session_map[session_id] = worker_id
        counts: Dict[str, int] = defaultdict(int)
        for w in session_map.values():
            counts[w] += 1
        for w in WORKER_URLS:
            active_sessions_gauge.labels(worker=w).set(counts[w])


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = MODEL
    messages: List[ChatMessage]
    stream: bool = True
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None


def _ollama_payload(body: "ChatRequest", messages: List[dict]) -> dict:
    # Ollama puts temperature and max_tokens (num_predict) inside an "options"
    # sub-dict rather than at the top level like the OpenAI API.
    payload: Dict = {"model": body.model, "messages": messages, "stream": body.stream}
    opts: Dict = {}
    if body.temperature is not None:
        opts["temperature"] = body.temperature
    if body.max_tokens is not None:
        opts["num_predict"] = body.max_tokens
    if opts:
        payload["options"] = opts
    return payload


@asynccontextmanager
async def lifespan(app: FastAPI):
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
    t0 = time.perf_counter()
    first = True

    async with http_client.stream("POST", url,
                                   json=_ollama_payload(body, messages)) as resp:
        async for line in resp.aiter_lines():
            if not line:
                continue
            if first:
                ttft_histogram.labels(worker=worker_id).observe(time.perf_counter() - t0)
                first = False
            yield f"data: {line}\n\n"
            if json.loads(line).get("done"):
                break

    yield "data: [DONE]\n\n"


@app.get("/metrics")
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
async def health():
    statuses: Dict[str, str] = {}
    for worker_id, url in WORKER_URLS.items():
        try:
            r = await http_client.get(f"{url}/api/tags", timeout=2.0)
            statuses[worker_id] = "up" if r.status_code == 200 else "down"
        except Exception:
            statuses[worker_id] = "down"
    return {"status": "ok", "workers": statuses}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT)
