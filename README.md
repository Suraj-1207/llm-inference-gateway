# PR Agent

A GitHub PR review agent with an LLM inference gateway. Built in Python using Groq and Ollama.

## What it does

- **Fetches** a pull request's diff and metadata from GitHub
- **Summarises** the PR using a local Ollama model
- **Posts** a code review comment via a ReAct agent loop
- **Evaluates** summary quality with an LLM-as-judge harness
- **Routes** inference requests across 3 Ollama workers using consistent hashing

## Results

KV-cache-aware routing vs round-robin on 3 local Ollama workers (Apple M1 Pro):

| Strategy           | Avg latency | p95    | Cache hit rate |
|--------------------|-------------|--------|----------------|
| Round-robin        | 3.511s      | 33.9s  | —              |
| Consistent hashing | 0.133s      | 0.155s | 67%            |

**96.2% faster** on cache-warm sessions.

## Project structure

```
github_fetcher.py   — fetch PR title, description, files, and diff from GitHub
summarise_pr.py     — one-shot PR summary via local Ollama
agent.py            — ReAct agent: fetches diff, posts review comment
eval.py             — offline eval harness, LLM-as-judge scoring
gateway.py          — FastAPI inference gateway with consistent-hash routing
benchmark.py        — latency benchmark: round-robin vs consistent hashing
```

## Setup

```bash
pip install -r requirements.txt
```

You need:
- A [Groq API key](https://console.groq.com) (free tier works) for `agent.py` and `eval.py`
- A GitHub personal access token with `repo` read scope
- [Ollama](https://ollama.com) with `llama3.2` pulled for `summarise_pr.py` and `gateway.py`

```bash
export GROQ_API_KEY=gsk_...
export GITHUB_TOKEN=ghp_...
```

## Usage

**Summarise a PR (Ollama):**
```bash
python summarise_pr.py psf/requests 6710 $GITHUB_TOKEN
```

**Post a review comment (Groq agent):**
```bash
python agent.py psf/requests 6710 $GITHUB_TOKEN
```

**Run the eval harness:**
```bash
python eval.py $GITHUB_TOKEN
```

**Run the inference gateway:**
```bash
# Start 3 Ollama instances
OLLAMA_HOST=127.0.0.1:11434 ollama serve &
OLLAMA_HOST=127.0.0.1:11435 ollama serve &
OLLAMA_HOST=127.0.0.1:11436 ollama serve &

python gateway.py
curl http://localhost:8000/health
```

**Benchmark round-robin vs consistent hashing:**
```bash
python benchmark.py
```

## How the gateway works

`gateway.py` sits in front of 3 Ollama workers and routes requests by `X-Session-ID` header. Same session → same worker, keeping that worker's KV cache warm for subsequent turns. Requests without a session ID fall back to round-robin.

The routing uses a consistent hash ring (MD5 + bisect, 150 virtual nodes per worker) so adding or removing a worker only disrupts the keys pointing at that worker's positions.

Prometheus metrics are exposed at `/metrics`.
