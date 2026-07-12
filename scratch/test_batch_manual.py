import asyncio
import logging
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent))

from app.model import ModelStub
from app.batcher import BatchManager

# Set up simple logging to stdout to watch batch processing prints
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

async def main():
    model = ModelStub()
    batch_manager = BatchManager(model, max_batch_size=4, window_ms=100)
    batch_manager.start()

    print("Firing 3 concurrent requests...")
    # Fire 3 concurrent inference requests
    tasks = [
        batch_manager.add_request("prompt A"),
        batch_manager.add_request("prompt B"),
        batch_manager.add_request("prompt C"),
    ]
    
    results = await asyncio.gather(*tasks)
    print(f"Results returned: {results}")

    # Ensure all completed correctly
    assert len(results) == 3
    assert results[0] == "echo response for: prompt A"
    assert results[1] == "echo response for: prompt B"
    assert results[2] == "echo response for: prompt C"
    
    print("Verification success: Requests were batched and returned correctly!")
    await batch_manager.stop()

if __name__ == "__main__":
    asyncio.run(main())
