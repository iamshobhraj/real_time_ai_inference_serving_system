import logging
import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Response, Request
from pydantic import BaseModel

from app import config
from app.model import ModelStub
from app.batcher import BatchManager
from app.cache import SemanticCache
from app.breaker import CircuitBreaker
from app.logging_config import setup_logging, request_id_var
from app.metrics import (
    INFERENCE_REQUESTS_TOTAL,
    INFERENCE_LATENCY_SECONDS,
    CACHE_HITS_TOTAL,
    CACHE_MISSES_TOTAL
)
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

# Initialize structured logging setup
setup_logging()
logger = logging.getLogger(__name__)

# Instantiate global components
model_stub = ModelStub()
batch_manager = BatchManager(
    model_stub,
    max_batch_size=config.BATCH_MAX_SIZE,
    window_ms=config.BATCH_WINDOW_MS
)
semantic_cache = SemanticCache(
    similarity_threshold=config.CACHE_SIMILARITY_THRESHOLD,
    ttl_seconds=config.CACHE_TTL_SECONDS,
    max_size=config.CACHE_MAX_SIZE
)
circuit_breaker = CircuitBreaker(
    failure_threshold=config.BREAKER_FAILURE_THRESHOLD,
    recovery_timeout_seconds=config.BREAKER_RECOVERY_TIMEOUT_SECONDS,
    half_open_max_requests=config.BREAKER_HALF_OPEN_MAX_REQUESTS
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Lifecycle startup: start background batch manager worker
    batch_manager.start()
    yield
    # Lifecycle shutdown: clean up background task
    await batch_manager.stop()

app = FastAPI(title="AI Inference Serving System", lifespan=lifespan)

# HTTP middleware to assign UUID request_id and bind to context variables
@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    token = request_id_var.set(req_id)
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        return response
    finally:
        request_id_var.reset(token)

class InferRequest(BaseModel):
    prompt: str

class InferResponse(BaseModel):
    response: str
    cached: bool
    similarity_score: float | None = None
    circuit_state: str

@app.post("/infer", response_model=InferResponse)
async def infer(request: InferRequest):
    INFERENCE_REQUESTS_TOTAL.inc()
    prompt = request.prompt
    start_time = time.time()
    
    # 1. Check circuit breaker state
    allowed = await circuit_breaker.allow_request()
    
    if not allowed:
        # Circuit is OPEN: Try fallback cache lookup
        cached_res, similarity = await semantic_cache.get(prompt)
        latency = time.time() - start_time
        INFERENCE_LATENCY_SECONDS.observe(latency)
        
        if cached_res is not None:
            CACHE_HITS_TOTAL.inc()
            logger.info(
                "Serving from fallback cache (Circuit is OPEN)",
                extra={
                    "cache_hit": True,
                    "circuit_state": "OPEN",
                    "latency_sec": latency
                }
            )
            return InferResponse(
                response=cached_res,
                cached=True,
                similarity_score=similarity,
                circuit_state="OPEN"
            )
        # Cache miss in OPEN state: Return degraded response
        CACHE_MISSES_TOTAL.inc()
        logger.error(
            "Circuit is OPEN and cache miss occurred. Blocking request.",
            extra={
                "cache_hit": False,
                "circuit_state": "OPEN",
                "latency_sec": latency
            }
        )
        raise HTTPException(
            status_code=503,
            detail="Service Unavailable: Circuit breaker is OPEN and cache missed."
        )

    # 2. Circuit is CLOSED or HALF_OPEN: Perform standard cache lookup
    cached_res, similarity = await semantic_cache.get(prompt)
    if cached_res is not None:
        CACHE_HITS_TOTAL.inc()
        latency = time.time() - start_time
        INFERENCE_LATENCY_SECONDS.observe(latency)
        logger.info(
            "Cache hit",
            extra={
                "cache_hit": True,
                "circuit_state": circuit_breaker.state.value,
                "latency_sec": latency
            }
        )
        return InferResponse(
            response=cached_res,
            cached=True,
            similarity_score=similarity,
            circuit_state=circuit_breaker.state.value
        )

    # 3. Cache Miss: Dispatch request to BatchManager
    CACHE_MISSES_TOTAL.inc()
    try:
        response = await batch_manager.add_request(prompt)
        
        # Record success to circuit breaker (only for actual model completions)
        await circuit_breaker.record_success()
        
        # Save response back to cache
        await semantic_cache.set(prompt, response)
        
        latency = time.time() - start_time
        INFERENCE_LATENCY_SECONDS.observe(latency)
        logger.info(
            "Inference request succeeded",
            extra={
                "cache_hit": False,
                "circuit_state": circuit_breaker.state.value,
                "latency_sec": latency
            }
        )
        
        return InferResponse(
            response=response,
            cached=False,
            circuit_state=circuit_breaker.state.value
        )
    except Exception as e:
        # Record failure to circuit breaker
        await circuit_breaker.record_failure()
        latency = time.time() - start_time
        INFERENCE_LATENCY_SECONDS.observe(latency)
        logger.error(
            "Inference request failed",
            extra={
                "cache_hit": False,
                "circuit_state": circuit_breaker.state.value,
                "latency_sec": latency,
                "error": str(e)
            }
        )
        raise HTTPException(
            status_code=503,
            detail=f"Service Unavailable: Model inference failed. Error: {str(e)}"
        )

@app.get("/metrics")
async def metrics():
    """Endpoint exposing Prometheus format observability metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/admin/toggle-failure")
async def toggle_failure(fail: bool):
    """Admin route to control model stub forced failures deterministically."""
    model_stub.force_failure = fail
    logger.info(f"Model failure forced status set to: {fail}")
    return {"forced_failure": fail}
