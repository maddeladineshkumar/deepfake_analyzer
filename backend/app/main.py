"""
FastAPI application entrypoint for WhatsApp Panic Shield.
Pre-initializes Phase 1–3 inference engines in lifespan, mounts CORS and API routers,
and enforces sanitized JSON error responses.
"""

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.v1.analyze import get_or_init_services
from backend.app.api.v1.analyze import router as analyze_router
from backend.app.config import settings
from backend.app.core.errors import PanicShieldError

logger = logging.getLogger(__name__)

_INTERNAL_LEAK_PATTERN = re.compile(
    r"(/dev/shm[^\s'\">)]*"
    r"|_?io\.BytesIO(?:\s+object\s+at\s+0x[0-9a-fA-F]+|[^\s'\">)]*)?"
    r"|BytesIO(?:\s+object\s+at\s+0x[0-9a-fA-F]+)?"
    r"|Traceback \(most recent call last\):.*)",
    re.DOTALL,
)


def _sanitize_error_text(text: str) -> str:
    """Redact internal memory paths, object addresses, or tracebacks from HTTP errors."""
    if not text:
        return ""
    return _INTERNAL_LEAK_PATTERN.sub("[redacted]", text).strip()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Warm up inference engines once at startup and close native resources on shutdown."""
    services = await asyncio.to_thread(get_or_init_services, app)
    try:
        yield
    finally:
        if getattr(app.state, "services", None) is services:
            delattr(app.state, "services")
        close_fn = getattr(services.cross_modal_service, "close", None)
        if callable(close_fn):
            try:
                await asyncio.to_thread(close_fn)
            except Exception as exc:  # noqa: BLE001 - shutdown cleanup must not raise
                logger.warning(
                    "CrossModalService.close() failed during shutdown (%s).",
                    type(exc).__name__,
                )


app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(PanicShieldError)
async def panic_shield_error_handler(
    _request: Request, exc: PanicShieldError
) -> JSONResponse:
    """Return structured, sanitized JSON for all domain PanicShieldError subclasses."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": type(exc).__name__,
            "message": _sanitize_error_text(exc.message),
            "detail": _sanitize_error_text(exc.detail),
        },
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(
    _request: Request, exc: Exception
) -> JSONResponse:
    """Prevent raw tracebacks or internal paths from leaking on unexpected errors."""
    logger.exception("Unhandled server exception: %s", type(exc).__name__)
    return JSONResponse(
        status_code=500,
        content={
            "error": "InternalServerError",
            "message": "An unexpected error occurred while processing the media.",
            "detail": "",
        },
    )


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "healthy"}


app.include_router(analyze_router)
