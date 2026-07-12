import asyncio
import time
import logging
from collections import OrderedDict
from typing import Optional, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class SemanticCache:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.93,
        ttl_seconds: int = 300,
        max_size: int = 1000,
    ):
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        self.max_size = max_size
        
        # Load SentenceTransformer model
        self.model = SentenceTransformer(model_name)
        
        # In-memory storage: OrderedDict maps prompt -> dict(embedding, response, timestamp)
        self.cache: OrderedDict[str, dict] = OrderedDict()
        
        # Cache metrics
        self.hits = 0
        self.misses = 0

    async def get(self, prompt: str) -> Tuple[Optional[str], Optional[float]]:
        """
        Looks up a prompt in the cache. 
        Returns (response, similarity_score) if hit, else (None, None).
        """
        current_time = time.time()
        
        # Direct exact match check
        if prompt in self.cache:
            entry = self.cache[prompt]
            if current_time - entry["timestamp"] <= self.ttl_seconds:
                self.cache.move_to_end(prompt)
                self.hits += 1
                logger.info(f"Cache hit (exact match) for prompt: {prompt[:30]}...")
                return entry["response"], 1.0
            else:
                # Evict expired entry
                self.cache.pop(prompt)

        # Generate embedding for incoming prompt (offload CPU-heavy encode to thread)
        prompt_emb = await asyncio.to_thread(self.model.encode, prompt)
        
        # Check semantic similarity against active cached entries
        best_prompt = None
        best_score = -1.0
        best_response = None
        
        expired_prompts = []
        
        # Iterate over cache to find the closest match
        for cached_prompt, entry in self.cache.items():
            if current_time - entry["timestamp"] > self.ttl_seconds:
                expired_prompts.append(cached_prompt)
                continue
                
            cached_emb = entry["embedding"]
            # Cosine similarity calculation
            norm_p = np.linalg.norm(prompt_emb)
            norm_c = np.linalg.norm(cached_emb)
            if norm_p == 0 or norm_c == 0:
                similarity = 0.0
            else:
                similarity = float(np.dot(prompt_emb, cached_emb) / (norm_p * norm_c))
                
            if similarity > best_score:
                best_score = similarity
                best_prompt = cached_prompt
                best_response = entry["response"]

        # Evict expired entries found during scan
        for expired in expired_prompts:
            self.cache.pop(expired, None)

        if best_score >= self.similarity_threshold and best_response is not None:
            # Shift match to MRU
            self.cache.move_to_end(best_prompt)
            self.hits += 1
            logger.info(f"Cache hit (semantic match, score={best_score:.4f}) for prompt: {prompt[:30]}...")
            return best_response, best_score

        self.misses += 1
        return None, None

    async def set(self, prompt: str, response: str):
        """Stores a prompt and its response in the cache."""
        current_time = time.time()
        
        # Evict oldest entry if size limit reached
        if len(self.cache) >= self.max_size:
            oldest_key, _ = self.cache.popitem(last=False)
            logger.info(f"Cache eviction (LRU): removed {oldest_key[:30]}...")
            
        prompt_emb = await asyncio.to_thread(self.model.encode, prompt)
        self.cache[prompt] = {
            "embedding": prompt_emb,
            "response": response,
            "timestamp": current_time,
        }
