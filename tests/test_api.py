import asyncio
import pytest
import pytest_asyncio
from httpx import AsyncClient, ASGITransport
from app.main import app, model_stub, semantic_cache, circuit_breaker, batch_manager
from app.breaker import State

@pytest_asyncio.fixture(autouse=True)
async def reset_components():
    # Reset all components between test cases
    model_stub.force_failure = False
    semantic_cache.cache.clear()
    semantic_cache.hits = 0
    semantic_cache.misses = 0
    
    async with circuit_breaker.lock:
        circuit_breaker.state = State.CLOSED
        circuit_breaker.failure_count = 0
        circuit_breaker.half_open_active_requests = 0
        circuit_breaker.half_open_successful_requests = 0
    
    # Start batch manager for the test
    batch_manager.start()
    yield
    # Stop batch manager cleanly
    await batch_manager.stop()

@pytest.mark.asyncio
async def test_end_to_end_flow():
    # Setup async client for fastapi
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        # 1. First run: cache miss, successful model run
        resp1 = await ac.post("/infer", json={"prompt": "Tell me how to write a Python decorator."})
        assert resp1.status_code == 200
        data1 = resp1.json()
        assert data1["response"] == "echo response for: Tell me how to write a Python decorator."
        assert data1["cached"] is False
        assert data1["circuit_state"] == "CLOSED"

        # 2. Second run (near-duplicate): cache hit
        resp2 = await ac.post("/infer", json={"prompt": "Can you show me how to create a Python decorator?"})
        assert resp2.status_code == 200
        data2 = resp2.json()
        assert data2["response"] == "echo response for: Tell me how to write a Python decorator."
        assert data2["cached"] is True
        assert data2["similarity_score"] > 0.93

@pytest.mark.asyncio
async def test_circuit_breaker_tripping_and_fallback():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        # Force model failures
        await ac.post("/admin/toggle-failure?fail=true")
        
        # Trip the circuit (threshold is 5)
        for _ in range(5):
            resp = await ac.post("/infer", json={"prompt": "Failure test"})
            assert resp.status_code == 503
        
        # Next requests should immediately return 503 cache misses
        resp_miss = await ac.post("/infer", json={"prompt": "Uncached prompt"})
        assert resp_miss.status_code == 503
        assert "Circuit breaker is OPEN" in resp_miss.json()["detail"]
        
        # Seed cache with a value (bypass check to insert direct)
        await semantic_cache.set("Cached query", "cached_val")
        
        # Request cached query -> should successfully serve from fallback cache despite OPEN circuit
        resp_fallback = await ac.post("/infer", json={"prompt": "Cached query"})
        assert resp_fallback.status_code == 200
        data = resp_fallback.json()
        assert data["response"] == "cached_val"
        assert data["cached"] is True
        assert data["circuit_state"] == "OPEN"

@pytest.mark.asyncio
async def test_metrics_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        # Perform an inference to increment requests total
        await ac.post("/infer", json={"prompt": "Tell me how to write a Python decorator."})
        
        # Query metrics endpoint
        resp = await ac.get("/metrics")
        assert resp.status_code == 200
        metrics_text = resp.text
        
        # Verify prometheus metrics format and values are present
        assert "inference_requests_total" in metrics_text
        assert "inference_latency_seconds" in metrics_text
        assert "cache_hits_total" in metrics_text
        assert "cache_misses_total" in metrics_text

