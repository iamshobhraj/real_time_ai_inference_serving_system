# Project Development Notes

## Step 1: Project Skeleton & Configuration
- Set up structure with `Dockerfile`, `docker-compose.yml`, `requirements.txt`, and basic FastAPI skeleton in `app/main.py`.
- Configured the container to use `uv` (`astral-sh/uv`) to speed up package installation.
- Preloaded `all-MiniLM-L6-v2` in the `Dockerfile` to optimize runtime initialization and testing speeds.
- Set up configurability via `app/config.py` read from environment variables.

### Design Decisions:
- Config parameters default to:
  - Batching: `BATCH_MAX_SIZE=32`, `BATCH_WINDOW_MS=50.0`
  - Caching: `CACHE_SIMILARITY_THRESHOLD=0.93`, `CACHE_TTL_SECONDS=300`, `CACHE_MAX_SIZE=1000`
  - Circuit Breaker: `BREAKER_FAILURE_THRESHOLD=5`, `BREAKER_RECOVERY_TIMEOUT_SECONDS=10.0`, `BREAKER_HALF_OPEN_MAX_REQUESTS=3`

## Step 2: Model Stub
- Implemented `ModelStub` with batch latency simulation (\(80ms + 5ms \times \text{batch\_size}\)) and an toggleable boolean flag (`force_failure`) for deterministic testing of the circuit breaker.

## Step 3: Dynamic Batching
- Implemented `BatchManager` using an async queue (`asyncio.Queue`) and `asyncio.Future` for request-response synchronization.
- Designed a non-blocking execution model: when a batch triggers, it fires a background processing task, freeing the queue worker to immediately start accumulating the next batch (the "dual buffer" concurrent batching requirement).
- Wrote unit tests in `tests/test_batcher.py` and validated timeout-based triggers, size-based triggers, error propagation, and mid-flight concurrent queueing.

## Step 4: Semantic Caching & Threshold Sweep
- Implemented `SemanticCache` using `SentenceTransformer('all-MiniLM-L6-v2')` for prompt encoding.
- Used NumPy to compute cosine similarity against cached representations. Implemented LRU eviction via Python's `OrderedDict` and time-based TTL invalidations.
- Ran a threshold sweep experiment in `scratch/threshold_sweep.py` comparing a base prompt (`"Tell me how to write a Python decorator."`) against query variations:
  - **Exact Match**: Similarity = `1.0000` (should cache hit)
  - **Near-Duplicate** (`"Can you show me how to create a Python decorator?"`): Similarity = `0.9552` (should cache hit)
  - **Related question** (`"What are Python decorators used for?"`): Similarity = `0.8111` (should cache miss / bypass)
  - **Unrelated question** (`"What is the capital of France?"`): Similarity = `0.0377` (should cache miss)
- **Threshold Justification**: Set `CACHE_SIMILARITY_THRESHOLD = 0.93`. This value is strictly higher than the related query score (`0.8111`) and safely below the phrasing variation score (`0.9552`), successfully filtering semantic differences while capturing identical intents.
- Tested all behaviors in `tests/test_cache.py`.

## Step 5: Circuit Breaker
- Implemented an explicit state machine for the `CircuitBreaker` in `app/breaker.py` supporting `CLOSED`, `OPEN`, and `HALF_OPEN` states.
- Utilized an `asyncio.Lock` to guarantee atomic state transitions during concurrent request checks.
- Features consecutive failure threshold tracking to trip from `CLOSED` to `OPEN`, a recovery cooldown timer to transition to `HALF_OPEN`, and request volume throttling in `HALF_OPEN` to verify target recovery.
- Wrote unit tests in `tests/test_breaker.py` testing consecutive tripping, timeout transitions, and recovery trials.

## Step 6: Integration & Request Flow Wiring
- Integrated all individual components (circuit breaker, semantic cache, dynamic batch manager) into `app/main.py` following the explicit request flow design.
- Implemented `app/logging_config.py` defining a custom structured JSON log formatter.
- Created HTTP middleware to generate unique `request_id` values (UUIDv4) and bind them to async task execution chains using `contextvars`.
- Injected metadata context (`cache_hit`, `circuit_state`, `latency_sec`, `error`) into logging records to print unified JSON lines for all requests.
- Validated routing flow, cache fallback, and circuit breaker transitions end-to-end in `tests/test_api.py`.

## Step 7: Observability Metrics
- Configured a `/metrics` route using `prometheus_client` to expose metrics in the standard Prometheus exposition format.
- Instruments tracked:
  - `inference_requests_total` (Counter): Cumulative request count.
  - `inference_latency_seconds` (Histogram): Request-level end-to-end latency.
  - `model_latency_seconds` (Histogram): Model-level execution latency.
  - `batch_size_distribution` (Histogram): Dynamic batch sizes grouped by bucket.
  - `cache_hits_total` / `cache_misses_total` (Counters): Semantic cache ratio tracking.
  - `circuit_breaker_state` (Gauge): Current state of the circuit (CLOSED=0, HALF_OPEN=1, OPEN=2).
  - `circuit_breaker_trips_total` (Counter): Trip count.
- Added test verification in `tests/test_api.py::test_metrics_endpoint` to confirm that metrics are populated correctly during operations.

## Step 8: Load Testing Script
- Developed an asynchronous load testing client in `scripts/load_test.py`.
- Consumes a queue of prompts featuring unique queries, near-duplicates (triggering cache hits), and related topics.
- Orchestrates concurrent HTTPX worker tasks and tracks success rates, throughput (req/sec), and latency distributions (avg, p50, p95, p99 percentiles).
