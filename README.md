# Real-Time AI Inference Serving System

A high-performance, production-grade AI inference serving system built with FastAPI, asyncio, and custom serving components.

This system is built from scratch without pre-built serving frameworks (Triton, BentoML) or circuit breaker libraries. It features custom implementations of **Dynamic Batching**, **Semantic Caching**, a **Circuit Breaker state machine**, and **observability endpoints** (Prometheus + JSON logs).

---

## Architecture Overview

```
Request ──> Circuit Breaker Check 
              ├── [OPEN] ──> Fallback Cache Lookup
              │                ├── [HIT]  ──> Return Cached Response
              │                └── [MISS] ──> Return 503 Service Unavailable (Degraded)
              │
              └── [CLOSED / HALF-OPEN]
                       └── Cache Lookup
                             ├── [HIT]  ──> Return Cached Response
                             └── [MISS] ──> Enqueue to BatchManager ──> Wait for Future ──> Save Cache ──> Return Response
```

---

## Core Components

### 1. Dynamic Batching (`BatchManager`)
- **Queue Coordination**: Incoming requests are appended to an `asyncio.Queue` along with a unique `asyncio.Future`.
- **Non-blocking Execution (Dual Buffer)**: When a batch is triggered (either because `BATCH_MAX_SIZE` is reached or the `BATCH_WINDOW_MS` window expires), the batch is processed in a separate async background task. This allows the queue worker to immediately start accumulating the next batch of requests while the first batch is mid-flight.
- **Result Mapping**: Once the model executes a batch, individual request futures are resolved, releasing the awaiting API routing handler.

### 2. Semantic Caching (`SemanticCache`)
- **Embeddings**: Uses `sentence-transformers` (`all-MiniLM-L6-v2`) to encode prompt strings into 384-dimensional vectors.
- **Cosine Similarity**: NumPy calculates cosine similarity of incoming prompt embeddings against active cache entries.
- **Eviction & TTL**: Implements in-memory LRU eviction via Python's `OrderedDict` combined with Time-To-Live (TTL) expiration.
- **Event-Loop Safety**: Embedding generation is CPU-heavy and run asynchronously in a thread pool via `asyncio.to_thread` to prevent event loop lag.

#### Caching Threshold Sweep & Justification
To determine the optimal semantic threshold, we evaluated cosine similarity across prompt pairs using `scratch/threshold_sweep.py`:
- **Exact Match** (identical): `1.0000` (Cache Hit)
- **Near-Duplicate** ("Can you show me how to create a Python decorator?"): `0.9552` (Cache Hit)
- **Related topic** ("What are Python decorators used for?"): `0.8111` (Bypassed / Cache Miss)
- **Unrelated query** ("What is the capital of France?"): `0.0377` (Bypassed / Cache Miss)

**Justification**: We set `CACHE_SIMILARITY_THRESHOLD = 0.93`. This value is strictly higher than related topic queries (`0.8111`) to prevent serving incorrect answers for different tasks, while staying safely below near-duplicate variations (`0.9552`) to ensure high cache reuse.

### 3. Circuit Breaker (`CircuitBreaker`)
An explicit async-locked state machine supporting:
- **CLOSED**: Requests proceed to the batcher. Consecutive model failures increment the failure count. If it reaches `BREAKER_FAILURE_THRESHOLD` (default: 5), the circuit trips to `OPEN`.
- **OPEN**: Active requests bypass the batcher and go straight to the fallback cache. Cache misses fail immediately with a `503 Service Unavailable`. After a cooldown period (`BREAKER_RECOVERY_TIMEOUT_SECONDS`), the circuit transitions to `HALF_OPEN`.
- **HALF_OPEN**: Allows a throttled number of concurrent test requests (`BREAKER_HALF_OPEN_MAX_REQUESTS`) to pass to the model.
  - If *any* test request fails, the circuit immediately re-trips back to `OPEN`.
  - If *all* test requests succeed, the circuit closes back to `CLOSED`.

---

## Benchmark & Load Test Results

We executed a concurrent load test using `scripts/load_test.py` with **20 concurrent client tasks** sending **200 requests** (featuring a realistic mix of unique queries, near-duplicates, and topic changes):

```
=============================================
                LOAD TEST RESULTS
=============================================
Target URL:         http://localhost:8000/infer
Concurrency:        20
Total Requests:     200
Successful:         200
Failed:             0
Total Elapsed Time: 1.16 seconds
Throughput:         171.86 req/sec
---------------------------------------------
Average Latency:    106.06 ms
p50 Latency:        18.59 ms (Highly optimized by Cache hits)
p95 Latency:        836.35 ms (Batcher queue wait under load)
p99 Latency:        906.57 ms (Batcher queue wait under load)
=============================================
```

- **p50 Latency (18.59 ms)**: Reflects the high efficiency of the semantic cache. Semantic hits return within a few milliseconds, keeping median response times extremely low.
- **p95/p99 Latency (836.35 ms / 906.57 ms)**: Under peak load, requests that miss the cache wait in the batch manager's queue to group into a batch, then experience model execution cost (base 80ms + 5ms per item).

---

## Observability

### 1. Prometheus Metrics (`/metrics`)
Exposes operational metrics in the standard exposition format:
- `inference_requests_total`: Cumulative inference request count.
- `inference_latency_seconds`: Histogram of request-level end-to-end latency.
- `model_latency_seconds`: Histogram of model-level batch execution times.
- `batch_size_distribution`: Histogram of dynamic batch sizes.
- `cache_hits_total` / `cache_misses_total`: Semantic cache hits and misses counters.
- `circuit_breaker_state`: Gauge of circuit breaker state (0=CLOSED, 1=HALF_OPEN, 2=OPEN).
- `circuit_breaker_trips_total`: Cumulative trip count.

### 2. Structured JSON Logging
All application logs are printed on `stderr` as structured JSON strings, carrying contextual request metadata and execution tracing context:
```json
{"timestamp": "2026-07-12T13:25:11", "level": "INFO", "message": "Inference request succeeded", "logger": "app.main", "request_id": "e30e7912-fa8a-4ba4-85fb-5b927dfa6003", "cache_hit": false, "circuit_state": "CLOSED", "latency_sec": 0.0964}
```

---

## Running the Application

### Method 1: Using Docker Compose (Recommended)
Build and spin up the complete environment (pre-caching sentence transformer weights inside the image):
```bash
docker-compose up --build
```
Access the application on `http://localhost:8000`.

### Method 2: Local Installation (with `uv`)
1. Create and activate a virtual environment:
   ```bash
   uv venv && source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   uv pip install -r requirements.txt
   ```
3. Run the server:
   ```bash
   PYTHONPATH=. uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```

### Running Tests
Execute the pytest suite covering all components (unit tests + full end-to-end routing):
```bash
PYTHONPATH=. pytest -v
```

### Running the Load Test
Start the server first, then run the client simulator:
```bash
python scripts/load_test.py --requests 200 --concurrency 20
```
