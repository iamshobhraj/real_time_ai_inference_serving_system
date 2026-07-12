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

