from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

# Total inference requests counter
INFERENCE_REQUESTS_TOTAL = Counter(
    "inference_requests_total", 
    "Total number of inference requests received"
)

# Request-level end-to-end latency histogram
INFERENCE_LATENCY_SECONDS = Histogram(
    "inference_latency_seconds",
    "End-to-end request latency in seconds",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0]
)

# Model execution latency histogram
MODEL_LATENCY_SECONDS = Histogram(
    "model_latency_seconds",
    "Model batch inference execution latency in seconds",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0]
)

# Batch size distribution histogram
BATCH_SIZE_DISTRIBUTION = Histogram(
    "batch_size_distribution",
    "Size of inference batches processed by the model",
    buckets=[1, 2, 4, 8, 12, 16, 24, 32, 48, 64]
)

# Cache hit/miss counters
CACHE_HITS_TOTAL = Counter(
    "cache_hits_total",
    "Total number of semantic cache hits"
)

CACHE_MISSES_TOTAL = Counter(
    "cache_misses_total",
    "Total number of semantic cache misses"
)

# Circuit breaker state gauge (0 = CLOSED, 1 = HALF_OPEN, 2 = OPEN)
CIRCUIT_BREAKER_STATE = Gauge(
    "circuit_breaker_state",
    "State of the circuit breaker (0=CLOSED, 1=HALF_OPEN, 2=OPEN)"
)

# Circuit breaker trip counter
CIRCUIT_BREAKER_TRIPS_TOTAL = Counter(
    "circuit_breaker_trips_total",
    "Total number of times the circuit breaker has tripped to OPEN"
)
