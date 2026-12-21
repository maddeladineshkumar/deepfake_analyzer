"""
Typed domain exception hierarchy for the WhatsApp Panic Shield detection engine.
Maps internal domain errors directly to standard HTTP status codes.
"""


class PanicShieldError(Exception):
    """Base exception for all WhatsApp Panic Shield errors."""

    def __init__(self, message: str, detail: str = "", status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail
        self.status_code = status_code

    def __str__(self) -> str:
        return self.message


class InvalidMediaError(PanicShieldError):
    """Raised when media is corrupt, empty, truncated, or unreadable."""

    def __init__(self, message: str = "Invalid or corrupt media payload", detail: str = "") -> None:
        super().__init__(message=message, detail=detail, status_code=400)


class UnsupportedFormatError(PanicShieldError):
    """Raised when media format/container is unsupported."""

    def __init__(self, message: str = "Unsupported media format", detail: str = "") -> None:
        super().__init__(message=message, detail=detail, status_code=415)


class MediaProcessingTimeoutError(PanicShieldError):
    """Raised when media decoding exceeds processing SLA."""

    def __init__(self, message: str = "Media decoding timed out", detail: str = "") -> None:
        super().__init__(message=message, detail=detail, status_code=504)


class AudioExtractionError(PanicShieldError):
    """Raised when audio stream extraction or resampling fails."""

    def __init__(self, message: str = "Failed to extract or normalize audio stream", detail: str = "") -> None:
        super().__init__(message=message, detail=detail, status_code=422)


class PayloadTooLargeError(PanicShieldError):
    """Raised when media payload size or duration exceeds configured resource limits."""

    def __init__(
        self,
        message: str = "Media payload exceeds maximum allowed size or duration",
        detail: str = "",
    ) -> None:
        super().__init__(message=message, detail=detail, status_code=413)


class MediaStorageError(PanicShieldError):
    """Raised when in-memory tmpfs storage allocation or write fails (e.g., ENOSPC)."""

    def __init__(
        self,
        message: str = "Insufficient temporary in-memory storage for media processing",
        detail: str = "",
    ) -> None:
        super().__init__(message=message, detail=detail, status_code=507)
