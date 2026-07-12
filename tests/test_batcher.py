import asyncio
import pytest
import pytest_asyncio
from app.model import ModelStub
from app.batcher import BatchManager

@pytest_asyncio.fixture
async def model():
    return ModelStub()

@pytest_asyncio.fixture
async def batch_manager(model):
    manager = BatchManager(model, max_batch_size=3, window_ms=100)
    manager.start()
    yield manager
    await manager.stop()

@pytest.mark.asyncio
async def test_single_request(batch_manager):
    # Tests a single request completing successfully
    res = await batch_manager.add_request("hello")
    assert res == "echo response for: hello"

@pytest.mark.asyncio
async def test_batch_by_size_limit(batch_manager):
    # Tests that reaching max batch size (3) triggers execution immediately without waiting 100ms
    start_time = asyncio.get_running_loop().time()
    
    results = await asyncio.gather(
        batch_manager.add_request("req1"),
        batch_manager.add_request("req2"),
        batch_manager.add_request("req3"),
    )
    
    duration = asyncio.get_running_loop().time() - start_time
    assert len(results) == 3
    # Max size = 3, so it should run immediately. 
    # Simulated model latency for batch size 3: 80ms + 3 * 5ms = 95ms.
    # Total duration should be close to 95ms (definitely < 150ms).
    assert duration < 0.15

@pytest.mark.asyncio
async def test_batch_by_timeout(batch_manager):
    # Tests that when max batch size is not hit, processing starts after the window timeout (100ms)
    start_time = asyncio.get_running_loop().time()
    
    results = await asyncio.gather(
        batch_manager.add_request("req1"),
        batch_manager.add_request("req2"),
    )
    
    duration = asyncio.get_running_loop().time() - start_time
    assert len(results) == 2
    # Two items, window is 100ms, model latency for size 2: 80ms + 2 * 5ms = 90ms.
    # Total duration should be at least 100ms + 90ms = 190ms.
    assert duration >= 0.18

@pytest.mark.asyncio
async def test_error_propagation(batch_manager, model):
    # Tests that model stub failure propagates exceptions to all futures in the batch
    model.force_failure = True
    
    with pytest.raises(RuntimeError) as exc_info:
        await asyncio.gather(
            batch_manager.add_request("req1"),
            batch_manager.add_request("req2"),
        )
    
    assert "inference failed" in str(exc_info.value)

@pytest.mark.asyncio
async def test_mid_flight_concurrency(batch_manager):
    # Tests that requests arriving while a batch is currently executing are queued for the next batch
    
    # Fire first batch (size 1) to trigger execution (which takes 80 + 5 = 85ms)
    t1 = asyncio.create_task(batch_manager.add_request("batch1_req1"))
    
    # Wait slightly so batch 1 is in-flight
    await asyncio.sleep(0.02)
    
    # Fire requests for batch 2
    t2 = asyncio.create_task(batch_manager.add_request("batch2_req1"))
    t3 = asyncio.create_task(batch_manager.add_request("batch2_req2"))
    
    res1 = await t1
    res2 = await t2
    res3 = await t3
    
    assert res1 == "echo response for: batch1_req1"
    assert res2 == "echo response for: batch2_req1"
    assert res3 == "echo response for: batch2_req2"
