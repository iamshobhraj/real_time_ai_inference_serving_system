import asyncio
import logging
import sys
from pathlib import Path
from httpx import AsyncClient, ASGITransport

sys.path.append(str(Path(__file__).parent.parent))

from app.main import app, batch_manager, circuit_breaker, model_stub

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] (%(filename)s:%(lineno)d) %(message)s")
logger = logging.getLogger(__name__)

async def main():
    logger.info("Starting manual API test...")
    
    # Start the application using AsyncClient context manager (triggers lifespan)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        logger.info("Client entered. Toggling failure to True...")
        # Toggle model failures to True
        resp = await ac.post("/admin/toggle-failure?fail=true")
        logger.info(f"Toggle response: {resp.status_code} - {resp.json()}")

        # Send first inference request (should fail and trigger circuit breaker failure)
        logger.info("Sending first inference request...")
        resp = await ac.post("/infer", json={"prompt": "Failure test 1"})
        logger.info(f"Infer response: {resp.status_code} - {resp.json()}")

if __name__ == "__main__":
    asyncio.run(main())
