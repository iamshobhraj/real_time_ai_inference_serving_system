import asyncio
import logging

logger = logging.getLogger(__name__)

class ModelStub:
    def __init__(self):
        self.force_failure = False

    async def predict_batch(self, batch: list[str]) -> list[str]:
        """Simulates batch inference with latency and deterministic failure mode."""
        # Check deterministic failure flag
        if self.force_failure:
            logger.error("Model stub: forced failure triggered")
            raise RuntimeError("Model stub: inference failed due to forced failure flag")

        # Simulate base latency of 80ms + 5ms per batch item
        latency_sec = (80.0 + len(batch) * 5.0) / 1000.0
        await asyncio.sleep(latency_sec)

        # Generate simple echo responses
        return [f"echo response for: {prompt}" for prompt in batch]
