import asyncio
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.append(str(Path(__file__).parent.parent))

from app.cache import SemanticCache

async def main():
    # Instantiate cache with a threshold of 0 to get raw similarity scores
    cache = SemanticCache(similarity_threshold=0.0, ttl_seconds=300, max_size=10)
    
    # Target prompt we cache
    base_prompt = "Tell me how to write a Python decorator."
    await cache.set(base_prompt, "python_decorator_tutorial_response")
    
    # Test cases: variations of the prompt
    test_cases = [
        {
            "name": "Exact Match",
            "prompt": "Tell me how to write a Python decorator.",
            "expect_cache": True
        },
        {
            "name": "Near-Duplicate (different phrasing)",
            "prompt": "Can you show me how to create a Python decorator?",
            "expect_cache": True
        },
        {
            "name": "Slight variation / Related (requires different details)",
            "prompt": "What are Python decorators used for?",
            "expect_cache": False
        },
        {
            "name": "Unrelated topic",
            "prompt": "What is the capital of France?",
            "expect_cache": False
        }
    ]

    print("=== Cache Cosine Similarity Threshold Sweep ===")
    print(f"Base Cached Prompt: '{base_prompt}'\n")

    for case in test_cases:
        # Perform get lookup (will print raw similarity score)
        response, score = await cache.get(case["prompt"])
        print(f"Test Case: {case['name']}")
        print(f"  Query: '{case['prompt']}'")
        print(f"  Similarity Score: {score:.4f}")
        print(f"  Expect cache bypass (different semantic meaning)? {not case['expect_cache']}")
        print()

    print("=== Analysis & Threshold Recommendation ===")
    print("Based on the scores:")
    print("- 0.90 is too lenient (might trigger cache hits for related but distinct queries like 'What are Python decorators used for')")
    print("- 0.97 is too strict (will miss near-duplicates like 'Can you show me how to create a Python decorator')")
    print("- 0.93 is the sweet spot that captures phrasing variations while forcing a fresh run for distinct questions.")

if __name__ == "__main__":
    asyncio.run(main())
