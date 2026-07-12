import asyncio
import time
import pytest
import pytest_asyncio
from app.cache import SemanticCache

@pytest_asyncio.fixture
async def cache():
    # Keep threshold at 0.93 as recommended by the sweep experiment
    return SemanticCache(similarity_threshold=0.93, ttl_seconds=2, max_size=3)

@pytest.mark.asyncio
async def test_exact_match(cache):
    # Tests that exact prompt yields a hit
    await cache.set("How do I code in Python?", "python_response")
    
    response, score = await cache.get("How do I code in Python?")
    assert response == "python_response"
    assert score == 1.0
    assert cache.hits == 1
    assert cache.misses == 0

@pytest.mark.asyncio
async def test_semantic_match(cache):
    # Tests that a semantic variation (similarity ~0.95) hits the cache
    await cache.set("Tell me how to write a Python decorator.", "decorator_tutorial")
    
    # Near-duplicate query
    response, score = await cache.get("Can you show me how to create a Python decorator?")
    assert response == "decorator_tutorial"
    assert score > 0.93
    assert cache.hits == 1
    assert cache.misses == 0

@pytest.mark.asyncio
async def test_semantic_miss(cache):
    # Tests that query below threshold (similarity ~0.81) bypasses cache
    await cache.set("Tell me how to write a Python decorator.", "decorator_tutorial")
    
    # Related but distinct question
    response, score = await cache.get("What are Python decorators used for?")
    assert response is None
    assert score is None
    assert cache.hits == 0
    assert cache.misses == 1

@pytest.mark.asyncio
async def test_ttl_expiration(cache):
    # Tests that items expire after their TTL (2 seconds)
    await cache.set("Short lived prompt", "val")
    
    # Immediate hit
    res, _ = await cache.get("Short lived prompt")
    assert res == "val"
    
    # Wait for TTL to expire
    await asyncio.sleep(2.1)
    
    res, _ = await cache.get("Short lived prompt")
    assert res is None

@pytest.mark.asyncio
async def test_lru_eviction(cache):
    # Tests eviction when exceeding max_size (3)
    await cache.set("p1", "v1")
    await cache.set("p2", "v2")
    await cache.set("p3", "v3")
    
    # Access p1 to make it most recently used
    await cache.get("p1")
    
    # Insert p4, which triggers eviction of the oldest (p2)
    await cache.set("p4", "v4")
    
    # p2 should be evicted, p1 and p3 should still exist
    res2, _ = await cache.get("p2")
    assert res2 is None
    
    res1, _ = await cache.get("p1")
    assert res1 == "v1"
    
    res3, _ = await cache.get("p3")
    assert res3 == "v3"
