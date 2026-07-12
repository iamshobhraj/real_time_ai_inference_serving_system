import asyncio
import pytest
import pytest_asyncio
from app.breaker import CircuitBreaker, State

@pytest_asyncio.fixture
async def breaker():
    # Construct breaker with small timeouts for fast testing
    return CircuitBreaker(
        failure_threshold=3,
        recovery_timeout_seconds=0.5,
        half_open_max_requests=2
    )

@pytest.mark.asyncio
async def test_closed_flow(breaker):
    # Tests that CLOSED state allows requests and success resets failure counts
    assert breaker.state == State.CLOSED
    assert await breaker.allow_request() is True
    
    await breaker.record_failure()
    assert breaker.failure_count == 1
    
    await breaker.record_success()
    assert breaker.failure_count == 0
    assert breaker.state == State.CLOSED

@pytest.mark.asyncio
async def test_tripping_to_open(breaker):
    # Tests that consecutive failures matching threshold trips to OPEN
    assert await breaker.allow_request() is True
    
    await breaker.record_failure()
    await breaker.record_failure()
    await breaker.record_failure()
    
    # State should now be OPEN
    assert breaker.state == State.OPEN
    # Incoming requests should be blocked
    assert await breaker.allow_request() is False

@pytest.mark.asyncio
async def test_cooldown_to_half_open(breaker):
    # Tests that circuit transitions to HALF_OPEN after recovery timeout
    await breaker.record_failure()
    await breaker.record_failure()
    await breaker.record_failure()
    
    assert breaker.state == State.OPEN
    assert await breaker.allow_request() is False
    
    # Wait for recovery timeout (0.5 seconds)
    await asyncio.sleep(0.6)
    
    # Next check should allow the request and transition to HALF_OPEN
    assert await breaker.allow_request() is True
    assert breaker.state == State.HALF_OPEN

@pytest.mark.asyncio
async def test_half_open_failure_re_trips(breaker):
    # Tests that any failure in HALF_OPEN immediately trips back to OPEN
    # Fail 3 times to open the circuit
    for _ in range(3):
        await breaker.record_failure()
    
    # Sleep to trigger HALF_OPEN transition
    await asyncio.sleep(0.6)
    assert await breaker.allow_request() is True
    assert breaker.state == State.HALF_OPEN
    
    # Record failure during half-open trial
    await breaker.record_failure()
    assert breaker.state == State.OPEN
    assert await breaker.allow_request() is False

@pytest.mark.asyncio
async def test_half_open_success_closes(breaker):
    # Tests that satisfying half_open_max_requests (2) successes closes the circuit
    for _ in range(3):
        await breaker.record_failure()
    
    await asyncio.sleep(0.6)
    
    # Request 1 allowed
    assert await breaker.allow_request() is True
    await breaker.record_success()
    assert breaker.state == State.HALF_OPEN
    
    # Request 2 allowed
    assert await breaker.allow_request() is True
    await breaker.record_success()
    
    # Circuit should transition to CLOSED
    assert breaker.state == State.CLOSED
    assert breaker.failure_count == 0
