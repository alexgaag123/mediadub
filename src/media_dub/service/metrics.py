from collections import deque

REQUEST_LATENCIES_MS: deque[float] = deque(maxlen=10_000)
TOTAL_REQUESTS: int = 0
