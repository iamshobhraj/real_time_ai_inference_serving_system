import asyncio
import time
from enum import Enum
import logging

logger = logging.getLogger(__name__)

class State(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"

class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_seconds: float = 10.0,
        half_open_max_requests: int = 3,
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self.half_open_max_requests = half_open_max_requests

        self.state = State.CLOSED
        self.failure_count = 0
        self.last_state_change = time.time()
        
        # Track active/successful test requests when testing recovery
        self.half_open_active_requests = 0
        self.half_open_successful_requests = 0
        
        # Initialize circuit breaker state metric (0 = CLOSED)
        try:
            from app.metrics import CIRCUIT_BREAKER_STATE
            CIRCUIT_BREAKER_STATE.set(0)
        except Exception:
            pass
        
        # Lock to ensure state transitions are atomic
        self._lock = None
        self._lock_loop = None

    @property
    def lock(self) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        if self._lock is None or self._lock_loop != loop:
            self._lock = asyncio.Lock()
            self._lock_loop = loop
        return self._lock


    async def allow_request(self) -> bool:
        """Checks whether the request is permitted to proceed to the model."""
        async with self.lock:
            current_time = time.time()
            
            # Transition from OPEN to HALF_OPEN after recovery timeout expires
            if self.state == State.OPEN:
                if current_time - self.last_state_change >= self.recovery_timeout_seconds:
                    logger.info("Recovery timeout expired. Moving circuit to HALF_OPEN.")
                    self._set_state(State.HALF_OPEN)
                    self.half_open_active_requests = 0
                    self.half_open_successful_requests = 0
                else:
                    # Circuit is OPEN and cooling down
                    return False
            
            if self.state == State.HALF_OPEN:
                # Limit concurrent test requests during half-open trial
                if self.half_open_active_requests >= self.half_open_max_requests:
                    return False
                self.half_open_active_requests += 1
                return True
                
            return True

    async def record_success(self):
        """Records a successful operation and resets or transitions state."""
        async with self.lock:
            if self.state == State.CLOSED:
                self.failure_count = 0
                
            elif self.state == State.HALF_OPEN:
                self.half_open_successful_requests += 1
                # If all trials succeed, close the circuit
                if self.half_open_successful_requests >= self.half_open_max_requests:
                    logger.info("All HALF_OPEN trials succeeded. Closing circuit.")
                    self._set_state(State.CLOSED)
                    self.failure_count = 0

    async def record_failure(self):
        """Records a failed operation, potentially tripping the circuit."""
        async with self.lock:
            if self.state == State.CLOSED:
                self.failure_count += 1
                # Trip circuit if failures cross threshold
                if self.failure_count >= self.failure_threshold:
                    logger.warning(f"Consecutive failures ({self.failure_count}) crossed threshold. Opening circuit.")
                    self._set_state(State.OPEN)
                    
            elif self.state == State.HALF_OPEN:
                # Any failure in HALF_OPEN immediately re-trips the circuit
                logger.warning("Failure occurred in HALF_OPEN. Re-opening circuit.")
                self._set_state(State.OPEN)

    def _set_state(self, new_state: State):
        """Internal helper to change state and log transitions."""
        logger.info(f"Circuit state transition: {self.state} -> {new_state}")
        self.state = new_state
        self.last_state_change = time.time()
        
        # Update Prometheus metrics
        try:
            from app.metrics import CIRCUIT_BREAKER_STATE, CIRCUIT_BREAKER_TRIPS_TOTAL
            state_mapping = {State.CLOSED: 0, State.HALF_OPEN: 1, State.OPEN: 2}
            CIRCUIT_BREAKER_STATE.set(state_mapping[new_state])
            if new_state == State.OPEN:
                CIRCUIT_BREAKER_TRIPS_TOTAL.inc()
        except Exception:
            pass
