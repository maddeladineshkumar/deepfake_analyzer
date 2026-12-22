"""
Application configuration for WhatsApp Panic Shield.
Loads settings from environment variables and optional `.env` file via Pydantic v2 BaseSettings.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central runtime configuration for the Panic Shield FastAPI backend."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    APP_NAME: str = "WhatsApp Panic Shield"
    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-2.5-flash"
    DEEPSEEK_API_KEY: str | None = None
    DEEPSEEK_MODEL: str = "deepseek-chat"
    MAX_CONCURRENT_INFERENCES: int = 3
    TORCH_NUM_THREADS: int = 2
    TORCH_NUM_INTEROP_THREADS: int = 1
    ONNX_INTRA_OP_THREADS: int = 2
    ASR_CPU_THREADS: int = 2
    MAX_UPLOAD_BYTES: int = 50 * 1024 * 1024
    HAMMING_THRESHOLD: int = 30
    AASIST_SPOOF_THRESHOLD: float = 0.75
    SIGLIP_OOC_THRESHOLD: float = 0.45
    BENCHMARK_MANIFEST_PATH: str = "tests/benchmark_data/manifest.json"
    AASIST_MODEL_PATH: str = "backend/app/models/aasist_l_int8.onnx"
    LLM_TIMEOUT_SECONDS: float = 5.0
    LLM_CIRCUIT_BREAKER_THRESHOLD: int = 3
    LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS: float = 60.0


settings = Settings()
