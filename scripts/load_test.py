import asyncio
import time
import argparse
import numpy as np
from httpx import AsyncClient

# List of prompts to simulate realistic traffic:
# Mix of unique queries, near-duplicates (for cache hits), and related topics
PROMPTS = [
    "Tell me how to write a Python decorator.",               # Base prompt
    "Can you show me how to create a Python decorator?",      # Cache hit (near-duplicate)
    "What are Python decorators used for?",                    # Cache miss (topic-related)
    "Explain async concurrency in Python.",                    # Unique query
    "How to use async and await in Python?",                   # Cache hit
    "How does asyncio event loop work?",                      # Unique query
    "Tell me about FastAPI framework.",                        # Unique query
    "How do I build APIs with FastAPI?",                       # Cache hit
    "What is the capital of Germany?",                         # Unique query
    "Which city is the capital of Germany?",                   # Cache hit
]

async def send_request(client: AsyncClient, url: str, prompt: str) -> float | None:
    """Dispatches a single inference request and returns its latency."""
    start = time.time()
    try:
        response = await client.post(url, json={"prompt": prompt}, timeout=10.0)
        duration = time.time() - start
        if response.status_code == 200:
            return duration
        else:
            return None
    except Exception:
        return None

async def worker(queue: asyncio.Queue, url: str, results: list[float]):
    """Worker task that consumes prompts from the queue and records request times."""
    async with AsyncClient() as client:
        while not queue.empty():
            try:
                prompt = await queue.get()
                latency = await send_request(client, url, prompt)
                if latency is not None:
                    results.append(latency)
                queue.task_done()
            except asyncio.CancelledError:
                break

async def run_load_test(url: str, total_requests: int, concurrency: int):
    """Orchestrates the load test execution."""
    queue = asyncio.Queue()
    results = []
    
    # Load prompts round-robin into the queue
    for i in range(total_requests):
        queue.put_nowait(PROMPTS[i % len(PROMPTS)])
        
    start_time = time.time()
    
    # Spawn concurrent worker tasks
    tasks = [
        asyncio.create_task(worker(queue, url, results))
        for _ in range(concurrency)
    ]
    
    await queue.join()
    
    # Cancel any remaining workers
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    
    total_time = time.time() - start_time
    success_count = len(results)
    failed_count = total_requests - success_count
    
    # Compute metrics
    throughput = success_count / total_time if total_time > 0 else 0
    p50 = np.percentile(results, 50) * 1000 if results else 0
    p95 = np.percentile(results, 95) * 1000 if results else 0
    p99 = np.percentile(results, 99) * 1000 if results else 0
    avg_latency = np.mean(results) * 1000 if results else 0
    
    print("\n" + "="*45)
    print("                LOAD TEST RESULTS")
    print("="*45)
    print(f"Target URL:         {url}")
    print(f"Concurrency:        {concurrency}")
    print(f"Total Requests:     {total_requests}")
    print(f"Successful:         {success_count}")
    print(f"Failed:             {failed_count}")
    print(f"Total Elapsed Time: {total_time:.2f} seconds")
    print(f"Throughput:         {throughput:.2f} req/sec")
    print("-"*45)
    print(f"Average Latency:    {avg_latency:.2f} ms")
    print(f"p50 Latency:        {p50:.2f} ms")
    print(f"p95 Latency:        {p95:.2f} ms")
    print(f"p99 Latency:        {p99:.2f} ms")
    print("="*45 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Async load test client for inference service.")
    parser.add_argument("--url", default="http://localhost:8000/infer", help="Target endpoint URL")
    parser.add_argument("--requests", type=int, default=200, help="Total number of requests")
    parser.add_argument("--concurrency", type=int, default=20, help="Concurrency limit")
    args = parser.parse_args()
    
    asyncio.run(run_load_test(args.url, args.requests, args.concurrency))
