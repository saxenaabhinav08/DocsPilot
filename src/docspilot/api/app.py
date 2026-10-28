"""FastAPI application and health route."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from docspilot.core.config import get_settings
from docspilot.core.logging import configure_logging


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Configure process logging when the application starts."""
    settings = get_settings()
    configure_logging(settings.log_level)
    yield


app = FastAPI(title="DocsPilot", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict[str, str]:
    """Report that the API process is responding."""
    return {"status": "ok"}
