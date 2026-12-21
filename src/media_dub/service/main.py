from fastapi import FastAPI

from media_dub.service.router import router

app = FastAPI(
    title="Media dub service",
    description="Service, which translates and voice overs given audios",
    version="0.0.1",
)

app.include_router(router)
