import asyncio
import logging
from typing import List, Tuple
from app.model import ModelStub

logger = logging.getLogger(__name__)

class BatchManager:
    def __init__(self, model_stub: ModelStub, max_batch_size: int, window_ms: float):
        self.model_stub = model_stub
        self.max_batch_size = max_batch_size
        self.window_seconds = window_ms / 1000.0
        self._queue = None
        self._queue_loop = None
        self.worker_task = None
        self.running = False

    @property
    def queue(self) -> asyncio.Queue:
        loop = asyncio.get_running_loop()
        if self._queue is None or self._queue_loop != loop:
            self._queue = asyncio.Queue()
            self._queue_loop = loop
        return self._queue


    def start(self):
        """Starts the background batching worker."""
        if self.running:
            logger.info("BatchManager background worker already running. Skipping start.")
            return
        self.running = True
        self.worker_task = asyncio.create_task(self._batch_worker())
        logger.info("BatchManager background worker started")


    async def stop(self):
        """Stops the background batching worker and cancels pending tasks."""
        self.running = False
        if self.worker_task:
            self.worker_task.cancel()
            try:
                await self.worker_task
            except asyncio.CancelledError:
                pass
            logger.info("BatchManager background worker stopped")

    async def add_request(self, prompt: str) -> str:
        """Adds a request to the queue and waits for its processing future."""
        # Create future for request coordination
        future = asyncio.get_running_loop().create_future()
        await self.queue.put((prompt, future))
        return await future

    async def _batch_worker(self):
        """Background loop accumulating requests and triggering batch processing."""
        while self.running:
            try:
                # Wait until there is at least one request in the queue
                prompt, future = await self.queue.get()
                batch = [(prompt, future)]
                
                # Start window timer from first item arrival
                start_time = asyncio.get_running_loop().time()
                
                while len(batch) < self.max_batch_size:
                    elapsed = asyncio.get_running_loop().time() - start_time
                    remaining = self.window_seconds - elapsed
                    if remaining <= 0:
                        break
                    
                    try:
                        # Wait for next items within the remaining window time
                        item = await asyncio.wait_for(self.queue.get(), timeout=remaining)
                        batch.append(item)
                    except asyncio.TimeoutError:
                        break
                
                # Fire off batch execution in background so worker can immediately collect the next batch
                asyncio.create_task(self._process_batch(batch))
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in batch worker: {e}")
                await asyncio.sleep(0.1)

    async def _process_batch(self, batch: List[Tuple[str, asyncio.Future]]):
        """Dispatches batch to model and sets results on individual futures."""
        import time
        prompts = [item[0] for item in batch]
        futures = [item[1] for item in batch]
        
        # Track batch size metric
        try:
            from app.metrics import BATCH_SIZE_DISTRIBUTION
            BATCH_SIZE_DISTRIBUTION.observe(len(prompts))
        except Exception:
            pass
            
        start_time = time.time()
        try:
            logger.info(f"Processing batch of size {len(prompts)}")
            responses = await self.model_stub.predict_batch(prompts)
            
            # Track model execution latency metric
            try:
                from app.metrics import MODEL_LATENCY_SECONDS
                MODEL_LATENCY_SECONDS.observe(time.time() - start_time)
            except Exception:
                pass
                
            for response, future in zip(responses, futures):
                if not future.done():
                    future.set_result(response)
        except Exception as e:
            logger.error(f"Batch processing failed: {e}")
            for future in futures:
                if not future.done():
                    future.set_exception(e)

