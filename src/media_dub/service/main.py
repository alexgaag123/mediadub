import time
from collections import deque

from fastapi import FastAPI, Request

import media_dub.service.metrics as metrics
from media_dub.service.router import router

app = FastAPI(
    title="Media dub service",
    description="Service, which translates and voice overs given audios",
    version="0.0.1",
)

@app.middleware("http")
async def track_request_metrics(request: Request, call_next):
    global TOTAL_REQUESTS
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    metrics.TOTAL_REQUESTS += 1
    metrics.REQUEST_LATENCIES_MS.append(elapsed_ms)
    return response


app.include_router(router)
