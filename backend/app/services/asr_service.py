"""
Tier 3 Multilingual Speech Transcription & Language ID Service
(Faster-Whisper CTranslate2 INT8).

Executes CPU-optimized CTranslate2 INT8 inference on 16 kHz mono audio using
an unbiased Romanized prompt (preventing Devanagari biasing against South Indian
languages) and Silero VAD silence filtering, with deterministic offline fallback.
"""

import atexit
import logging
import math
import os
import pickle
import re
import select
import struct
import subprocess
import sys
import threading
import time
import unicodedata
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal as scipy_signal

# Enable Zen 4 AVX-512 packed GEMM kernel acceleration before CTranslate2 import.
os.environ.setdefault("CT2_USE_EXPERIMENTAL_PACKED_GEMM", "1")

try:
    from faster_whisper import WhisperModel
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import _LANGUAGE_CODES, Tokenizer
    from faster_whisper.transcribe import (
        TranscriptionOptions,
        get_suppressed_tokens,
        restore_speech_timestamps,
    )
    from faster_whisper.vad import VadOptions, collect_chunks, get_speech_timestamps
except ImportError:  # pragma: no cover - runtime guard if faster-whisper is missing
    WhisperModel = None  # type: ignore[assignment,misc]
    pad_or_trim = None  # type: ignore[assignment]
    _LANGUAGE_CODES = ()  # type: ignore[assignment]
    Tokenizer = None  # type: ignore[assignment,misc]
    TranscriptionOptions = None  # type: ignore[assignment,misc]
    get_suppressed_tokens = None  # type: ignore[assignment]
    restore_speech_timestamps = None  # type: ignore[assignment]
    VadOptions = None  # type: ignore[assignment,misc]
    collect_chunks = None  # type: ignore[assignment]
    get_speech_timestamps = None  # type: ignore[assignment]

from backend.app.schemas.speech_vision import ASRResult

logger = logging.getLogger(__name__)

DEFAULT_MODEL_SIZE: str = "small"
DEFAULT_DEVICE: str = "cpu"
DEFAULT_COMPUTE_TYPE: str = "int8"
DEFAULT_CPU_THREADS: int = 4
DEFAULT_NUM_WORKERS: int = 1
DEFAULT_BEAM_SIZE: int = 5
DEFAULT_MAX_NEW_TOKENS: int = 128
DEFAULT_DECODE_TIMEOUT_SECONDS: float = 8.0
PROMPT_OVERLAP_THRESHOLD: float = 0.85
STATUS_FILTERED_PROMPT_LEAKAGE: str = "FILTERED_PROMPT_LEAKAGE"
TARGET_SAMPLE_RATE: int = 16000
SILENCE_RMS_THRESHOLD: float = 0.005
MIN_SILENCE_DURATION_MS: int = 500
NEUTRAL_INITIAL_PROMPT: str = (
    "WhatsApp forwarded audio message. Indian news, politics, and local events."
)
FALLBACK_DEFAULT_LANGUAGE: str = "en"
FALLBACK_LANGUAGE_PROBABILITY: float = 0.85
FALLBACK_TRANSCRIPT: str = (
    "Spoken audio segment detected (offline ASR fallback active)."
)
_LANGUAGE_ALIASES: dict[str, str] = {
    "english": "en",
    "eng": "en",
    "hindi": "hi",
    "hin": "hi",
    "tamil": "ta",
    "tam": "ta",
    "telugu": "te",
    "tel": "te",
    "bengali": "bn",
    "bangla": "bn",
    "ben": "bn",
    "marathi": "mr",
    "mar": "mr",
    "kannada": "kn",
    "kan": "kn",
    "malayalam": "ml",
    "mal": "ml",
    "gujarati": "gu",
    "guj": "gu",
    "punjabi": "pa",
    "panjabi": "pa",
    "pan": "pa",
    "urdu": "ur",
    "urd": "ur",
    "assamese": "as",
    "asm": "as",
    "nepali": "ne",
    "nep": "ne",
    "sanskrit": "sa",
    "san": "sa",
    "sindhi": "sd",
    "snd": "sd",
    "odia": "or",
    "oriya": "or",
}
_FALLBACK_WHISPER_LANGUAGES: frozenset[str] = frozenset(
    {
        "af", "am", "ar", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs",
        "ca", "cs", "cy", "da", "de", "el", "en", "es", "et", "eu", "fa", "fi",
        "fo", "fr", "gl", "gu", "ha", "haw", "he", "hi", "hr", "ht", "hu", "hy",
        "id", "is", "it", "ja", "jw", "ka", "kk", "km", "kn", "ko", "la", "lb",
        "ln", "lo", "lt", "lv", "mg", "mi", "mk", "ml", "mn", "mr", "ms", "mt",
        "my", "ne", "nl", "nn", "no", "oc", "pa", "pl", "ps", "pt", "ro", "ru",
        "sa", "sd", "si", "sk", "sl", "sn", "so", "sq", "sr", "su", "sv", "sw",
        "ta", "te", "tg", "th", "tk", "tl", "tr", "tt", "uk", "ur", "uz", "vi",
        "yi", "yo", "zh", "yue",
    }
)
_WHISPER_LANGUAGE_CODES: frozenset[str] = (
    frozenset(_LANGUAGE_CODES) if _LANGUAGE_CODES else _FALLBACK_WHISPER_LANGUAGES
)
_FLOAT32_MAX: float = float(np.finfo(np.float32).max)
_IPC_HEADER = struct.Struct("!I")
_IPC_MAX_FRAME_BYTES: int = 128 * 1024 * 1024
_REPO_ROOT: str = str(Path(__file__).resolve().parents[3])
_ORIG_WHISPER_MODEL_CLS = WhisperModel
_ORIG_WHISPER_TRANSCRIBE = (
    getattr(WhisperModel, "transcribe", None) if WhisperModel is not None else None
)
_PROMPT_CLAUSE_SPLIT_RE = re.compile(r"[.!?;]+")


def _normalize_language_hint(
    language: str | None,
    supported_languages: object = None,
) -> str | None:
    """
    Normalize caller language hints (e.g. 'EN', 'hi-IN', 'Hindi', 'auto')
    to Whisper's lowercase ISO code, falling back to auto-ID if unsupported.
    """
    if language is None:
        return None
    if not isinstance(language, str):
        logger.warning(
            "Invalid non-string language hint %r; falling back to auto-ID.",
            language,
        )
        return None
    hint = language.strip().lower()
    if not hint or hint in {"auto", "unknown"}:
        return None

    hint = _LANGUAGE_ALIASES.get(hint, hint)
    if "-" in hint or "_" in hint:
        primary = hint.replace("_", "-").split("-", 1)[0].strip()
        if primary:
            hint = _LANGUAGE_ALIASES.get(primary, primary)

    allowed = (
        supported_languages
        if isinstance(supported_languages, (list, tuple, set, frozenset))
        else _WHISPER_LANGUAGE_CODES
    )
    if hint not in allowed:
        logger.warning(
            "Unsupported language hint %r for Whisper model; falling back to auto-ID.",
            language,
        )
        return None

    return hint


def _contains_devanagari(text: str) -> bool:
    """Return True if text contains any Devanagari codepoint (U+0900..U+097F)."""
    return any(0x0900 <= ord(ch) <= 0x097F for ch in text)


def _normalize_prompt_tokens(text: str) -> tuple[str, list[str]]:
    """Lowercase text and keep only Unicode letter/number/mark tokens."""
    buf: list[str] = []
    for ch in unicodedata.normalize("NFKC", text).lower():
        if unicodedata.category(ch)[0] in ("L", "N", "M"):
            buf.append(ch)
        else:
            buf.append(" ")
    tokens = "".join(buf).split()
    return " ".join(tokens), tokens


def _is_prompt_leakage(text: str, initial_prompt: str) -> bool:
    """
    Return True only when transcript text is mostly prompt-only echo with
    negligible leftover non-prompt content (<= 1 non-prompt token alongside a
    full contiguous prompt clause and high prompt overlap).
    """
    if not text or not initial_prompt:
        return False
    t_norm, t_tokens = _normalize_prompt_tokens(text)
    p_norm, p_tokens = _normalize_prompt_tokens(initial_prompt)
    if not t_tokens or not p_tokens:
        return False

    t_set = set(t_tokens)
    p_set = set(p_tokens)
    non_prompt_count = sum(1 for tok in t_tokens if tok not in p_set)
    min_sub_tokens = min(len(p_tokens), 4)

    p_clauses: list[str] = []
    for raw_clause in _PROMPT_CLAUSE_SPLIT_RE.split(initial_prompt):
        c_norm, c_tokens = _normalize_prompt_tokens(raw_clause)
        if len(c_tokens) >= min_sub_tokens:
            p_clauses.append(c_norm)

    padded_t = f" {t_norm} "
    padded_p = f" {p_norm} "
    clause_match = any(f" {clause} " in padded_t for clause in p_clauses)

    # Rule A: Pure prompt-only text (zero non-prompt tokens)
    if non_prompt_count == 0:
        return bool(
            clause_match
            or (
                len(t_norm) >= 12
                and len(t_tokens) >= min_sub_tokens
                and padded_t in padded_p
            )
        )

    # Rule B: Near-exact prompt echo with at most 1 stray non-prompt token
    if non_prompt_count <= 1 and len(t_tokens) >= min_sub_tokens and clause_match:
        overlap = len(t_set & p_set)
        min_prompt_coverage = min(len(p_set), max(4, math.ceil(0.6 * len(p_set))))
        if (
            overlap >= min_prompt_coverage
            and (overlap / len(t_set)) >= PROMPT_OVERLAP_THRESHOLD
        ):
            return True

    return False


def _compute_rms(samples: np.ndarray) -> float:
    """Compute root-mean-square energy of a 1-D waveform via float64 accumulation."""
    if samples.size == 0:
        return 0.0
    mean_sq = float(np.mean(np.square(samples, dtype=np.float64), dtype=np.float64))
    return math.sqrt(max(0.0, mean_sq))


def _normalize_waveform(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    Validate, downmix to mono, scale integer PCM if needed, and
    bandlimited-resample to 16 kHz contiguous float32.
    """
    if isinstance(sample_rate, bool) or not isinstance(
        sample_rate, (int, np.integer)
    ):
        raise ValueError(  # noqa: TRY004
            f"sample_rate must be an integer, got {type(sample_rate).__name__}"
        )
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sr}")

    arr = np.asarray(waveform)
    if arr.size == 0:
        return np.empty(0, dtype=np.float32)

    if np.issubdtype(arr.dtype, np.unsignedinteger):
        mid = float(1 << (arr.dtype.itemsize * 8 - 1))
        arr_num: np.ndarray = (arr.astype(np.float64) - mid) / mid
    elif np.issubdtype(arr.dtype, np.signedinteger):
        scale = float(1 << (arr.dtype.itemsize * 8 - 1))
        arr_num = arr.astype(np.float64) / scale
    elif np.issubdtype(arr.dtype, np.floating):
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError("Waveform contains non-finite (NaN or Inf) samples")
        if arr.dtype != np.float32 and float(np.max(np.abs(arr))) > _FLOAT32_MAX:
            raise ValueError("Waveform amplitude exceeds finite float32 range")
        arr_num = arr
    else:
        raise ValueError(f"Unsupported waveform dtype: {arr.dtype}")

    if arr_num.ndim == 1:
        mono: np.ndarray = arr_num
    elif arr_num.ndim == 2:
        if arr_num.shape[0] == 1:
            mono = arr_num[0]
        elif arr_num.shape[1] == 1:
            mono = arr_num[:, 0]
        elif arr_num.shape[1] <= 8 and arr_num.shape[0] >= arr_num.shape[1]:
            mono = arr_num.mean(axis=1, dtype=np.float64)
        elif arr_num.shape[0] <= 8 and arr_num.shape[1] > arr_num.shape[0]:
            mono = arr_num.mean(axis=0, dtype=np.float64)
        else:
            raise ValueError(f"Unsupported 2D waveform shape: {arr_num.shape}")
    else:
        raise ValueError(f"Waveform must be 1D or 2D, got {arr_num.ndim}D")

    if sr != TARGET_SAMPLE_RATE:
        mono_f64 = np.asarray(mono, dtype=np.float64)
        g = math.gcd(TARGET_SAMPLE_RATE, sr)
        up = TARGET_SAMPLE_RATE // g
        down = sr // g
        if up <= 1000 and down <= 1000:
            mono = scipy_signal.resample_poly(mono_f64, up, down)
        else:
            ratio = TARGET_SAMPLE_RATE / float(sr)
            target_len = max(1, round(float(mono_f64.size) * ratio))
            mono = scipy_signal.resample(mono_f64, target_len)

    if mono.dtype != np.float32:
        if not bool(np.all(np.isfinite(mono))):
            raise ValueError("Normalized waveform contains non-finite samples")
        if mono.size > 0 and float(np.max(np.abs(mono))) > _FLOAT32_MAX:
            raise ValueError(
                "Normalized waveform amplitude exceeds finite float32 range"
            )

    return np.ascontiguousarray(mono, dtype=np.float32)


def _write_exact(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    total = len(data)
    while written < total:
        n = os.write(fd, view[written:])
        if n <= 0:
            raise BrokenPipeError("Short write on ASR worker IPC pipe")
        written += n


def _write_frame(fd: int, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    if len(payload) > _IPC_MAX_FRAME_BYTES:
        raise ValueError(f"ASR IPC frame exceeds limit ({len(payload)} bytes)")
    _write_exact(fd, _IPC_HEADER.pack(len(payload)))
    _write_exact(fd, payload)


def _read_exact(fd: int, n: int, deadline: float | None = None) -> bytes:
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        if deadline is not None:
            timeout = deadline - time.monotonic()
            if timeout <= 0.0:
                raise TimeoutError("ASR worker IPC read timed out")
            ready, _, _ = select.select([fd], [], [], timeout)
            if not ready:
                raise TimeoutError("ASR worker IPC read timed out")
        chunk = os.read(fd, remaining)
        if not chunk:
            raise EOFError("ASR worker IPC pipe closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _read_frame(fd: int, deadline: float | None = None) -> Any:
    header = _read_exact(fd, _IPC_HEADER.size, deadline=deadline)
    (length,) = _IPC_HEADER.unpack(header)
    if length > _IPC_MAX_FRAME_BYTES:
        raise ValueError(f"ASR IPC frame exceeds limit ({length} bytes)")
    payload = _read_exact(fd, length, deadline=deadline)
    return pickle.loads(payload)


def _asr_subprocess_worker_stdio() -> int:
    """
    Isolated Faster-Whisper worker process speaking length-prefixed frames over
    stdin/stdout (with fd 1 redirected to stderr so C++/Python prints cannot
    corrupt IPC). Avoids multiprocessing.spawn (<stdin> failures) and
    resource_tracker semaphore warnings on SIGKILLed timeouts.
    """
    ipc_in_fd = sys.stdin.fileno()
    ipc_out_fd = os.dup(sys.stdout.fileno())
    try:
        sys.stdout.flush()
    except OSError:
        pass
    try:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.stdout = sys.stderr
    except OSError:
        pass

    try:
        config = _read_frame(ipc_in_fd)
        if not isinstance(config, dict):
            raise TypeError(f"Expected worker config dict, got {type(config).__name__}")
        cpu_threads = int(config.get("cpu_threads", DEFAULT_CPU_THREADS))
        os.environ.setdefault("CT2_USE_EXPERIMENTAL_PACKED_GEMM", "1")
        os.environ.setdefault("OMP_NUM_THREADS", str(cpu_threads))
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        worker_svc = ASRService(
            model_size_or_path=config["model_size_or_path"],
            device=config["device"],
            compute_type=config["compute_type"],
            cpu_threads=cpu_threads,
            num_workers=int(config.get("num_workers", DEFAULT_NUM_WORKERS)),
            beam_size=int(config.get("beam_size", DEFAULT_BEAM_SIZE)),
            download_root=config.get("download_root"),
            local_files_only=bool(config.get("local_files_only", False)),
            initial_prompt=config.get("initial_prompt", NEUTRAL_INITIAL_PROMPT),
            max_new_tokens=config.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS),
            decode_timeout_seconds=None,
            use_subprocess=False,
        )
        _write_frame(ipc_out_fd, ("ready", not worker_svc.using_fallback))
    except BaseException as exc:  # noqa: BLE001
        try:
            _write_frame(ipc_out_fd, ("init_error", f"{type(exc).__name__}: {exc}"))
        except OSError:
            pass
        try:
            os.close(ipc_out_fd)
        except OSError:
            pass
        return 1

    try:
        while True:
            try:
                msg = _read_frame(ipc_in_fd)
            except (EOFError, OSError):
                break
            if not isinstance(msg, tuple) or not msg:
                continue
            cmd = msg[0]
            if cmd == "close":
                break
            if cmd == "transcribe":
                _, samples_16k, duration_seconds, lang_hint = msg
                try:
                    if worker_svc.model is None:
                        res = ASRResult(
                            detected_language=lang_hint or FALLBACK_DEFAULT_LANGUAGE,
                            language_probability=FALLBACK_LANGUAGE_PROBABILITY,
                            transcript=FALLBACK_TRANSCRIPT,
                            english_translation=(
                                FALLBACK_TRANSCRIPT
                                if (lang_hint or FALLBACK_DEFAULT_LANGUAGE) == "en"
                                else ""
                            ),
                            duration_seconds=duration_seconds,
                            has_speech=True,
                            status="OK",
                        )
                    elif worker_svc._can_use_single_encode():
                        res = worker_svc._transcribe_single_encode(
                            samples_16k=samples_16k,
                            duration_seconds=duration_seconds,
                            lang_hint=lang_hint,
                        )
                    else:
                        res = worker_svc._transcribe_generic(
                            samples_16k=samples_16k,
                            duration_seconds=duration_seconds,
                            lang_hint=lang_hint,
                        )
                    _write_frame(ipc_out_fd, ("ok", res.model_dump()))
                except MemoryError:
                    _write_frame(ipc_out_fd, ("error", "MemoryError"))
                except Exception as exc:  # noqa: BLE001
                    _write_frame(ipc_out_fd, ("error", f"{type(exc).__name__}: {exc}"))
    finally:
        try:
            os.close(ipc_out_fd)
        except OSError:
            pass
    return 0


class ASRService:
    """
    Faster-Whisper CTranslate2 INT8 ASR service with Silero VAD filtering,
    unbiased Romanized prompting, single-encode path, and offline fallback.
    """

    def __init__(
        self,
        model_size_or_path: str | None = DEFAULT_MODEL_SIZE,
        device: str = DEFAULT_DEVICE,
        compute_type: str = DEFAULT_COMPUTE_TYPE,
        cpu_threads: int = DEFAULT_CPU_THREADS,
        num_workers: int = DEFAULT_NUM_WORKERS,
        beam_size: int = DEFAULT_BEAM_SIZE,
        download_root: str | None = None,
        local_files_only: bool = False,
        initial_prompt: str = NEUTRAL_INITIAL_PROMPT,
        max_new_tokens: int | None = DEFAULT_MAX_NEW_TOKENS,
        decode_timeout_seconds: float | None = DEFAULT_DECODE_TIMEOUT_SECONDS,
        use_subprocess: bool = True,
    ) -> None:
        if (
            isinstance(cpu_threads, bool)
            or not isinstance(cpu_threads, int)
            or cpu_threads < 1
        ):
            raise ValueError(f"cpu_threads must be >= 1, got {cpu_threads}")
        if (
            isinstance(num_workers, bool)
            or not isinstance(num_workers, int)
            or num_workers < 1
        ):
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        if (
            isinstance(beam_size, bool)
            or not isinstance(beam_size, int)
            or beam_size < 1
        ):
            raise ValueError(f"beam_size must be >= 1, got {beam_size}")
        if not isinstance(device, str) or not device.strip():
            raise ValueError("device must be a non-empty string")
        if not isinstance(compute_type, str) or not compute_type.strip():
            raise ValueError("compute_type must be a non-empty string")
        if model_size_or_path is not None and (
            not isinstance(model_size_or_path, str)
            or not model_size_or_path.strip()
        ):
            raise ValueError(
                "model_size_or_path must be None or a non-empty string"
            )
        if not isinstance(initial_prompt, str):
            raise ValueError("initial_prompt must be a string")  # noqa: TRY004
        if _contains_devanagari(initial_prompt):
            raise ValueError(
                "initial_prompt must not contain Devanagari script to avoid "
                "South Indian language suppression"
            )
        if max_new_tokens is not None and (
            isinstance(max_new_tokens, bool)
            or not isinstance(max_new_tokens, int)
            or max_new_tokens < 1
        ):
            raise ValueError(
                f"max_new_tokens must be None or >= 1, got {max_new_tokens}"
            )
        if decode_timeout_seconds is not None and (
            isinstance(decode_timeout_seconds, bool)
            or not isinstance(decode_timeout_seconds, (int, float))
            or not math.isfinite(decode_timeout_seconds)
            or decode_timeout_seconds <= 0.0
        ):
            raise ValueError(
                f"decode_timeout_seconds must be None or finite > 0, got {decode_timeout_seconds}"
            )

        self.model_size_or_path: str | None = model_size_or_path
        self.device: str = device.strip()
        self.compute_type: str = compute_type.strip()
        self.cpu_threads: int = int(cpu_threads)
        self.num_workers: int = int(num_workers)
        self.beam_size: int = int(beam_size)
        self.download_root: str | None = download_root
        self.local_files_only: bool = bool(local_files_only)
        self.initial_prompt: str = initial_prompt
        self.max_new_tokens: int | None = max_new_tokens
        self.decode_timeout_seconds: float | None = (
            float(decode_timeout_seconds)
            if decode_timeout_seconds is not None
            else None
        )
        self._use_subprocess: bool = bool(
            use_subprocess
            and self.decode_timeout_seconds is not None
            and self.model_size_or_path is not None
            and WhisperModel is not None
            and _ORIG_WHISPER_MODEL_CLS is not None
            and WhisperModel is _ORIG_WHISPER_MODEL_CLS
        )

        self._lock = threading.Lock()
        self._lock_guard = threading.Lock()
        self._worker_lock = threading.Lock()
        self._worker_proc: subprocess.Popen[bytes] | None = None
        self.model: Any | None = None
        self._using_fallback: bool = True

        self._initialize_model()
        if self._use_subprocess:
            weak_self = weakref.ref(self)

            def _cleanup_worker() -> None:
                inst = weak_self()
                if inst is not None:
                    inst.close()

            atexit.register(_cleanup_worker)

    def _worker_config(self) -> dict[str, Any]:
        return {
            "model_size_or_path": self.model_size_or_path,
            "device": self.device,
            "compute_type": self.compute_type,
            "cpu_threads": self.cpu_threads,
            "num_workers": self.num_workers,
            "beam_size": self.beam_size,
            "download_root": self.download_root,
            "local_files_only": self.local_files_only,
            "initial_prompt": self.initial_prompt,
            "max_new_tokens": self.max_new_tokens,
        }

    def _stop_worker_unlocked(self, graceful: bool = True) -> None:
        proc = self._worker_proc
        self._worker_proc = None
        if proc is None:
            return

        stdin = proc.stdin
        stdout = proc.stdout

        if stdin is not None:
            if graceful and proc.poll() is None:
                try:
                    _write_frame(stdin.fileno(), ("close",))
                except (OSError, ValueError):
                    pass
            try:
                stdin.close()
            except OSError:
                pass

        if stdout is not None:
            try:
                stdout.close()
            except OSError:
                pass

        if proc.poll() is None:
            if graceful:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is None:
                proc.kill()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass

    def warmup(self) -> None:
        """Pre-spawn the ASR subprocess worker so the first audio request avoids cold-start latency."""
        if not self._use_subprocess:
            return
        with self._worker_lock:
            try:
                self._ensure_worker_unlocked()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "ASR worker warmup failed (%s: %s); will retry lazily.",
                    type(exc).__name__,
                    exc,
                )

    def close(self) -> None:
        """Stop any active ASR subprocess worker cleanly."""
        with self._worker_lock:
            self._stop_worker_unlocked(graceful=True)

    def _ensure_worker_unlocked(self) -> subprocess.Popen[bytes]:
        proc = self._worker_proc
        if (
            proc is not None
            and proc.poll() is None
            and proc.stdin is not None
            and proc.stdout is not None
        ):
            return proc

        self._stop_worker_unlocked(graceful=False)

        worker_env = os.environ.copy()
        existing_pp = worker_env.get("PYTHONPATH", "")
        if _REPO_ROOT not in existing_pp.split(os.pathsep):
            worker_env["PYTHONPATH"] = (
                f"{_REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else _REPO_ROOT
            )
        worker_env.setdefault("CT2_USE_EXPERIMENTAL_PACKED_GEMM", "1")
        worker_env.setdefault("OMP_NUM_THREADS", str(self.cpu_threads))
        worker_env.setdefault("OPENBLAS_NUM_THREADS", "1")
        worker_env.setdefault("MKL_NUM_THREADS", "1")

        proc = subprocess.Popen(
            [sys.executable, "-m", "backend.app.services.asr_service", "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            env=worker_env,
            close_fds=True,
        )
        self._worker_proc = proc

        assert proc.stdin is not None and proc.stdout is not None
        init_timeout = max(30.0, float(self.decode_timeout_seconds or 8.0))
        deadline = time.monotonic() + init_timeout
        try:
            _write_frame(proc.stdin.fileno(), self._worker_config())
            msg = _read_frame(proc.stdout.fileno(), deadline=deadline)
        except Exception as exc:
            self._stop_worker_unlocked(graceful=False)
            raise RuntimeError(
                f"ASR worker failed to initialize: {type(exc).__name__}: {exc}"
            ) from exc

        if not isinstance(msg, tuple) or not msg or msg[0] != "ready":
            detail = msg[1] if isinstance(msg, tuple) and len(msg) > 1 else msg
            self._stop_worker_unlocked(graceful=False)
            raise RuntimeError(f"ASR worker initialization failed: {detail}")
        self._using_fallback = not bool(msg[1])
        return proc

    @property
    def using_fallback(self) -> bool:
        """Whether offline ASR fallback is active instead of Faster-Whisper."""
        return self._using_fallback

    def _initialize_model(self) -> None:
        if self.model_size_or_path is None:
            logger.info(
                "ASRService initialized without model weights; using fallback."
            )
            return
        if WhisperModel is None:
            logger.warning(
                "faster-whisper is unavailable; activating offline ASR fallback."
            )
            return
        if self._use_subprocess:
            # Model weights load lazily inside the killable spawn subprocess worker
            # so stuck CTranslate2 decodes can be terminated cleanly without leaks.
            self._using_fallback = False
            return

        kwargs: dict[str, Any] = {
            "device": self.device,
            "compute_type": self.compute_type,
            "cpu_threads": self.cpu_threads,
        }
        if self.num_workers != DEFAULT_NUM_WORKERS:
            kwargs["num_workers"] = self.num_workers
        if self.download_root is not None:
            kwargs["download_root"] = self.download_root
        if self.local_files_only:
            kwargs["local_files_only"] = True

        try:
            self.model = WhisperModel(self.model_size_or_path, **kwargs)
            self._using_fallback = False
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Unable to load Faster-Whisper model '%s' (%s); "
                "activating offline ASR fallback.",
                self.model_size_or_path,
                exc,
            )
            self.model = None
            self._using_fallback = True

    def _can_use_single_encode(self) -> bool:
        """Return True for an unpatched faster_whisper.WhisperModel instance."""
        if (
            WhisperModel is None
            or pad_or_trim is None
            or Tokenizer is None
            or TranscriptionOptions is None
            or get_suppressed_tokens is None
            or restore_speech_timestamps is None
            or VadOptions is None
            or collect_chunks is None
            or get_speech_timestamps is None
        ):
            return False
        if not isinstance(self.model, WhisperModel):
            return False
        if "transcribe" in getattr(self.model, "__dict__", {}):
            return False
        return (
            getattr(type(self.model), "transcribe", None)
            is _ORIG_WHISPER_TRANSCRIBE
        )

    def _transcribe_single_encode(
        self,
        samples_16k: np.ndarray,
        duration_seconds: float,
        lang_hint: str | None,
    ) -> ASRResult:
        """
        Execute Silero VAD gating + single-pass Whisper encoder -> language ID ->
        decoder. Avoids redundant 2x encoder passes and short-circuits empty VAD.
        """
        assert self.model is not None
        assert (
            VadOptions is not None
            and get_speech_timestamps is not None
            and collect_chunks is not None
        )
        assert (
            pad_or_trim is not None
            and Tokenizer is not None
            and TranscriptionOptions is not None
        )
        assert (
            get_suppressed_tokens is not None
            and restore_speech_timestamps is not None
        )

        vad_options = VadOptions(
            min_silence_duration_ms=MIN_SILENCE_DURATION_MS
        )
        speech_chunks = get_speech_timestamps(samples_16k, vad_options)
        if not speech_chunks:
            return ASRResult(
                detected_language="unknown",
                language_probability=0.0,
                transcript="",
                english_translation="",
                duration_seconds=duration_seconds,
                has_speech=False,
                status="OK",
            )

        audio_chunks, _ = collect_chunks(samples_16k, speech_chunks)
        vad_audio = (
            np.concatenate(audio_chunks, axis=0)
            if audio_chunks
            else np.empty(0, dtype=np.float32)
        )
        if vad_audio.size == 0:
            return ASRResult(
                detected_language="unknown",
                language_probability=0.0,
                transcript="",
                english_translation="",
                duration_seconds=duration_seconds,
                has_speech=False,
                status="OK",
            )

        features = self.model.feature_extractor(vad_audio)
        if features.ndim < 2 or features.shape[-1] <= 1:
            return ASRResult(
                detected_language="unknown",
                language_probability=0.0,
                transcript="",
                english_translation="",
                duration_seconds=duration_seconds,
                has_speech=False,
                status="OK",
            )

        nb_max_frames = int(self.model.feature_extractor.nb_max_frames)
        content_frames = int(features.shape[-1]) - 1
        first_segment = pad_or_trim(
            features[:, : min(nb_max_frames, content_frames)]
        )
        encoder_output = self.model.encode(first_segment)

        is_multilingual = bool(self.model.model.is_multilingual)
        if lang_hint is None:
            if not is_multilingual:
                detected_language = "en"
                language_probability = 1.0
            else:
                lang_results = self.model.model.detect_language(
                    encoder_output
                )[0]
                if not lang_results:
                    logger.warning(
                        "Whisper language detection returned no candidates; "
                        "treating segment as non-speech."
                    )
                    return ASRResult(
                        detected_language="unknown",
                        language_probability=0.0,
                        transcript="",
                        english_translation="",
                        duration_seconds=duration_seconds,
                        has_speech=False,
                        status="OK",
                    )
                top_token, top_prob = lang_results[0]
                detected_language = (
                    top_token[2:-2]
                    if top_token.startswith("<|")
                    and top_token.endswith("|>")
                    else str(top_token)
                )
                if detected_language not in _WHISPER_LANGUAGE_CODES:
                    logger.warning(
                        "Unexpected language token %r from Whisper; "
                        "treating segment as non-speech.",
                        top_token,
                    )
                    return ASRResult(
                        detected_language="unknown",
                        language_probability=0.0,
                        transcript="",
                        english_translation="",
                        duration_seconds=duration_seconds,
                        has_speech=False,
                        status="OK",
                    )
                prob_f = float(top_prob)
                language_probability = (
                    max(0.0, min(1.0, prob_f))
                    if math.isfinite(prob_f)
                    else 0.0
                )
        else:
            detected_language = (
                lang_hint
                if (is_multilingual or lang_hint == "en")
                else "en"
            )
            language_probability = 1.0

        tokenizer = Tokenizer(
            self.model.hf_tokenizer,
            is_multilingual,
            task="transcribe",
            language=detected_language,
        )
        options = TranscriptionOptions(
            beam_size=self.beam_size,
            best_of=self.beam_size,
            patience=1.0,
            length_penalty=1.0,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            log_prob_threshold=-1.0,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
            condition_on_previous_text=False,
            prompt_reset_on_temperature=0.5,
            temperatures=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            initial_prompt=self.initial_prompt,
            prefix=None,
            suppress_blank=True,
            suppress_tokens=get_suppressed_tokens(tokenizer, [-1]),
            without_timestamps=False,
            max_initial_timestamp=1.0,
            word_timestamps=False,
            prepend_punctuations="\"'“¿([{-",
            append_punctuations="\"'.。,，!！?？:：”)]}、",
            multilingual=False,
            max_new_tokens=self.max_new_tokens,
            clip_timestamps="0",
            hallucination_silence_threshold=None,
            hotwords=None,
        )
        segments_iter = self.model.generate_segments(
            features,
            tokenizer,
            options,
            False,
            encoder_output=encoder_output,
        )
        segments = list(
            restore_speech_timestamps(
                segments_iter, speech_chunks, TARGET_SAMPLE_RATE
            )
        )

        return self._build_asr_result(
            segments=segments,
            detected_language=detected_language,
            language_probability=language_probability,
            duration_seconds=duration_seconds,
            initial_prompt=self.initial_prompt,
        )

    def _transcribe_generic(
        self,
        samples_16k: np.ndarray,
        duration_seconds: float,
        lang_hint: str | None,
    ) -> ASRResult:
        """Transcribe via WhisperModel.transcribe() fallback path."""
        assert self.model is not None
        segments_iter, info = self.model.transcribe(
            samples_16k,
            language=lang_hint,
            task="transcribe",
            condition_on_previous_text=False,
            max_new_tokens=self.max_new_tokens,
            initial_prompt=self.initial_prompt,
            vad_filter=True,
            vad_parameters={
                "min_silence_duration_ms": MIN_SILENCE_DURATION_MS
            },
        )
        segments = list(segments_iter)

        raw_lang = getattr(info, "language", None)
        detected_language = (
            str(raw_lang).strip()
            if raw_lang is not None and str(raw_lang).strip()
            else "unknown"
        )
        raw_prob = getattr(info, "language_probability", 0.0)
        try:
            prob_f = float(raw_prob) if raw_prob is not None else 0.0
        except (TypeError, ValueError):
            prob_f = 0.0
        if not math.isfinite(prob_f):
            prob_f = 0.0
        language_probability = max(0.0, min(1.0, prob_f))

        return self._build_asr_result(
            segments=segments,
            detected_language=detected_language,
            language_probability=language_probability,
            duration_seconds=duration_seconds,
            initial_prompt=self.initial_prompt,
        )

    def _transcribe_subprocess(
        self,
        samples_16k: np.ndarray,
        duration_seconds: float,
        lang_hint: str | None,
    ) -> ASRResult:
        """Run Faster-Whisper decode inside a killable worker subprocess."""
        timeout = self.decode_timeout_seconds
        with self._worker_lock:
            try:
                proc = self._ensure_worker_unlocked()
                assert proc.stdin is not None and proc.stdout is not None
                _write_frame(
                    proc.stdin.fileno(),
                    ("transcribe", samples_16k, duration_seconds, lang_hint),
                )
                deadline = (
                    (time.monotonic() + timeout) if timeout is not None else None
                )
                msg = _read_frame(proc.stdout.fileno(), deadline=deadline)
            except TimeoutError:
                logger.warning(
                    "Faster-Whisper decode exceeded %.2fs wall-clock timeout; killing worker subprocess and returning FAILED.",
                    float(timeout or 0.0),
                )
                self._stop_worker_unlocked(graceful=False)
                return ASRResult(
                    detected_language="unknown",
                    language_probability=0.0,
                    transcript="",
                    english_translation="",
                    duration_seconds=duration_seconds,
                    has_speech=False,
                    status="FAILED",
                )
            except MemoryError:
                self._stop_worker_unlocked(graceful=False)
                raise
            except (EOFError, BrokenPipeError, OSError) as exc:
                logger.error(
                    "ASR worker subprocess error (%s: %s)", type(exc).__name__, exc
                )
                self._stop_worker_unlocked(graceful=False)
                return ASRResult(
                    detected_language="unknown",
                    language_probability=0.0,
                    transcript="",
                    english_translation="",
                    duration_seconds=duration_seconds,
                    has_speech=False,
                    status="FAILED",
                )
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Faster-Whisper subprocess transcription failed (%s: %s)",
                    type(exc).__name__,
                    exc,
                )
                self._stop_worker_unlocked(graceful=False)
                return ASRResult(
                    detected_language="unknown",
                    language_probability=0.0,
                    transcript="",
                    english_translation="",
                    duration_seconds=duration_seconds,
                    has_speech=False,
                    status="FAILED",
                )

        if isinstance(msg, tuple) and len(msg) == 2 and msg[0] == "ok":
            return ASRResult.model_validate(msg[1])
        err = msg[1] if isinstance(msg, tuple) and len(msg) > 1 else msg
        if err == "MemoryError":
            raise MemoryError("ASR worker reported MemoryError")
        logger.error("Faster-Whisper worker returned error: %s", err)
        return ASRResult(
            detected_language="unknown",
            language_probability=0.0,
            transcript="",
            english_translation="",
            duration_seconds=duration_seconds,
            has_speech=False,
            status="FAILED",
        )

    @staticmethod
    def _build_asr_result(
        segments: list[Any],
        detected_language: str,
        language_probability: float,
        duration_seconds: float,
        initial_prompt: str = "",
    ) -> ASRResult:
        kept_parts: list[str] = []
        filtered_leakage = False
        for seg in segments:
            raw_text = getattr(seg, "text", None)
            if raw_text is None:
                continue
            seg_text = str(raw_text).strip()
            if not seg_text:
                continue
            if initial_prompt and _is_prompt_leakage(seg_text, initial_prompt):
                logger.warning("Filtered Whisper prompt-leakage segment: %r", seg_text)
                filtered_leakage = True
                continue
            kept_parts.append(seg_text)
        transcript = " ".join(kept_parts).strip()
        if transcript and initial_prompt and _is_prompt_leakage(transcript, initial_prompt):
            logger.warning("Filtered Whisper prompt-leakage transcript: %r", transcript)
            filtered_leakage = True
            transcript = ""

        clean_lang = (
            detected_language.strip()
            if detected_language.strip()
            else "unknown"
        )
        if not transcript:
            return ASRResult(
                detected_language="unknown",
                language_probability=0.0,
                transcript="",
                english_translation="",
                duration_seconds=duration_seconds,
                has_speech=False,
                status=STATUS_FILTERED_PROMPT_LEAKAGE if filtered_leakage else "OK",
            )

        english_translation = transcript if clean_lang == "en" else ""
        return ASRResult(
            detected_language=clean_lang,
            language_probability=language_probability,
            transcript=transcript,
            english_translation=english_translation,
            duration_seconds=duration_seconds,
            has_speech=True,
            status="OK",
        )

    def transcribe_audio(
        self,
        audio_samples_16k: np.ndarray | None,
        sample_rate: int = TARGET_SAMPLE_RATE,
        language: str | None = None,
    ) -> ASRResult:
        """
        Transcribe 16 kHz mono audio using CTranslate2 INT8 Faster-Whisper
        (`task='transcribe'`) with RMS silence filtering and Silero VAD gating.
        """
        if audio_samples_16k is None:
            return ASRResult(
                detected_language="unknown",
                language_probability=0.0,
                transcript="",
                english_translation="",
                duration_seconds=0.0,
                has_speech=False,
            )

        try:
            samples_16k = _normalize_waveform(audio_samples_16k, sample_rate)
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Invalid audio samples passed to ASRService: %s", exc
            )
            return ASRResult(
                detected_language="unknown",
                language_probability=0.0,
                transcript="",
                english_translation="",
                duration_seconds=0.0,
                has_speech=False,
                status="FAILED",
            )

        if samples_16k.size == 0:
            return ASRResult(
                detected_language="unknown",
                language_probability=0.0,
                transcript="",
                english_translation="",
                duration_seconds=0.0,
                has_speech=False,
            )

        duration_seconds = float(samples_16k.size) / float(TARGET_SAMPLE_RATE)

        # Silence / energy guard
        if _compute_rms(samples_16k) < SILENCE_RMS_THRESHOLD:
            return ASRResult(
                detected_language="unknown",
                language_probability=0.0,
                transcript="",
                english_translation="",
                duration_seconds=duration_seconds,
                has_speech=False,
            )

        lang_hint = _normalize_language_hint(
            language,
            supported_languages=getattr(self.model, "supported_languages", None),
        )

        if self._use_subprocess:
            return self._transcribe_subprocess(
                samples_16k=samples_16k,
                duration_seconds=duration_seconds,
                lang_hint=lang_hint,
            )

        if self.model is None:
            det_lang = lang_hint or FALLBACK_DEFAULT_LANGUAGE
            eng_trans = FALLBACK_TRANSCRIPT if det_lang == "en" else ""
            return ASRResult(
                detected_language=det_lang,
                language_probability=FALLBACK_LANGUAGE_PROBABILITY,
                transcript=FALLBACK_TRANSCRIPT,
                english_translation=eng_trans,
                duration_seconds=duration_seconds,
                has_speech=True,
                status="OK",
            )

        with self._lock_guard:
            active_lock = self._lock

        def _locked_decode() -> ASRResult:
            timeout = self.decode_timeout_seconds
            acquired = (
                active_lock.acquire(timeout=timeout)
                if timeout is not None
                else active_lock.acquire()
            )
            if not acquired:
                raise TimeoutError(
                    f"ASR decode lock busy beyond {timeout or 0.0:.2f}s timeout"
                )
            try:
                if self._can_use_single_encode():
                    return self._transcribe_single_encode(
                        samples_16k=samples_16k,
                        duration_seconds=duration_seconds,
                        lang_hint=lang_hint,
                    )
                return self._transcribe_generic(
                    samples_16k=samples_16k,
                    duration_seconds=duration_seconds,
                    lang_hint=lang_hint,
                )
            finally:
                active_lock.release()

        try:
            return self._run_with_timeout(
                _locked_decode, duration_seconds, active_lock=active_lock
            )
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("Faster-Whisper transcription failed: %s", exc)
            return ASRResult(
                detected_language="unknown",
                language_probability=0.0,
                transcript="",
                english_translation="",
                duration_seconds=duration_seconds,
                has_speech=False,
                status="FAILED",
            )

    def _run_with_timeout(
        self,
        fn: Callable[[], ASRResult],
        duration_seconds: float,
        active_lock: Any | None = None,
    ) -> ASRResult:
        """Execute decode in a daemon worker thread with a hard wall-clock timeout."""
        timeout = self.decode_timeout_seconds
        if timeout is None:
            return fn()

        done = threading.Event()
        holder: dict[str, Any] = {}

        def _worker() -> None:
            try:
                holder["result"] = fn()
            except BaseException as exc:  # noqa: BLE001
                holder["exc"] = exc
            finally:
                done.set()

        worker = threading.Thread(
            target=_worker, name="asr-decode-worker", daemon=True
        )
        worker.start()
        if not done.wait(timeout=timeout):
            if active_lock is not None:
                with self._lock_guard:
                    if self._lock is active_lock:
                        # Detach the wedged lock so subsequent calls are not blocked
                        # by the timed-out worker thread while it finishes/releases old lock.
                        self._lock = threading.Lock()
            logger.warning(
                "Faster-Whisper decode exceeded %.2fs wall-clock timeout; returning FAILED.",
                timeout,
            )
            return ASRResult(
                detected_language="unknown",
                language_probability=0.0,
                transcript="",
                english_translation="",
                duration_seconds=duration_seconds,
                has_speech=False,
                status="FAILED",
            )

        if "exc" in holder:
            raise holder["exc"]
        result: ASRResult = holder["result"]
        return result


if __name__ == "__main__" and "--worker" in sys.argv[1:]:
    raise SystemExit(_asr_subprocess_worker_stdio())
