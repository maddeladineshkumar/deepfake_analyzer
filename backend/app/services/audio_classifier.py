"""
Tier 2 Audio Anti-Spoofing Classifier (AASIST-L ONNX INT8 + Acoustic Fallback).

Executes raw-waveform deepfake / voice-clone detection on 16 kHz mono audio
using fixed (1, 64600) tensor slices with Hann cross-fade padding and calibrated
sigmoid logit-difference scoring: P(spoof) = sigmoid(logit_0 - logit_1).
"""

import logging
import math
import os
import threading
import time

import numpy as np
from scipy import signal as scipy_signal

# Disable ONNX Runtime background OneCollector telemetry before importing onnxruntime
# (prevents external telemetry sockets/eventfds and enforces NFR-03 zero-telemetry privacy).
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - runtime guard if onnxruntime is missing
    ort = None  # type: ignore[assignment]

from backend.app.schemas.forensics import AudioSpoofResult

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH: str = "backend/app/models/aasist_l_int8.onnx"
TARGET_SAMPLE_RATE: int = 16000
FIXED_NUM_SAMPLES: int = 64600  # ~4.0375s at 16 kHz
MIN_SPEECH_SAMPLES: int = 16000  # 1.0s at 16 kHz
SILENCE_RMS_THRESHOLD: float = 0.005
HANN_FADE_SAMPLES: int = 200
FALLBACK_ZCR_THRESHOLD: float = 0.040
FALLBACK_SPOOF_PROB: float = 0.88
FALLBACK_BONAFIDE_PROB: float = 0.12
SPOOF_DECISION_THRESHOLD: float = 0.75
DEFAULT_INTRA_OP_THREADS: int = 4
_FLOAT32_MAX: float = float(np.finfo(np.float32).max)


def _sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid function."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _compute_rms(samples: np.ndarray) -> float:
    """Compute root-mean-square energy of a 1-D waveform using float64 accumulation."""
    if samples.size == 0:
        return 0.0
    mean_sq = float(np.mean(np.square(samples, dtype=np.float64), dtype=np.float64))
    return math.sqrt(max(0.0, mean_sq))


def _compute_zcr(samples: np.ndarray) -> float:
    """Compute zero-crossing rate in [0.0, 1.0] without -0.0 signbit ambiguity."""
    if samples.size < 2:
        return 0.0
    non_neg = samples >= 0.0
    crossings = np.count_nonzero(non_neg[:-1] != non_neg[1:])
    return float(crossings) / float(samples.size - 1)


def _normalize_waveform(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    Validate, downmix to mono, scale integer PCM if needed, and bandlimited-resample to 16 kHz float32.
    """
    if waveform is None:
        raise ValueError("Waveform must not be None")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
        raise ValueError(f"sample_rate must be an integer, got {type(sample_rate).__name__}")
    sr = int(sample_rate)
    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sr}")

    arr = np.asarray(waveform)
    if arr.size == 0:
        raise ValueError("Waveform array is empty")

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
            target_len = max(1, round(float(mono_f64.size) * TARGET_SAMPLE_RATE / float(sr)))
            mono = scipy_signal.resample(mono_f64, target_len)

    if mono.dtype != np.float32:
        if not bool(np.all(np.isfinite(mono))):
            raise ValueError("Normalized waveform contains non-finite samples")
        if float(np.max(np.abs(mono))) > _FLOAT32_MAX:
            raise ValueError("Normalized waveform amplitude exceeds finite float32 range")

    return np.ascontiguousarray(mono, dtype=np.float32)


def _hann_repeat_to_fixed(
    waveform_1d: np.ndarray,
    target_len: int = FIXED_NUM_SAMPLES,
    fade_len: int = HANN_FADE_SAMPLES,
) -> np.ndarray:
    """
    Cyclically repeat a 16k-64.6k sample waveform to target_len (64,600) with a
    200-sample Hann window cross-fade at each repeat boundary to avoid click artifacts.
    """
    if waveform_1d.size == 0:
        raise ValueError("Cannot repeat empty waveform")
    if waveform_1d.size >= target_len:
        return np.ascontiguousarray(waveform_1d[:target_len], dtype=np.float32)
    if waveform_1d.size == 1 or fade_len <= 0:
        reps = math.ceil(float(target_len) / float(waveform_1d.size))
        return np.ascontiguousarray(np.tile(waveform_1d, reps)[:target_len], dtype=np.float32)

    eff_fade = min(fade_len, int(waveform_1d.size) // 2)
    if eff_fade < 1:
        reps = math.ceil(float(target_len) / float(waveform_1d.size))
        return np.ascontiguousarray(np.tile(waveform_1d, reps)[:target_len], dtype=np.float32)

    src = np.asarray(waveform_1d, dtype=np.float32)
    n = int(src.size)
    window = np.hanning(eff_fade * 2).astype(np.float32)
    fade_in = window[:eff_fade]
    fade_out = window[eff_fade:]

    step = n - eff_fade
    overlap = src[-eff_fade:] * fade_out + src[:eff_fade] * fade_in
    unit = np.concatenate((overlap, src[eff_fade:step]))

    k = ((target_len - n) + step - 1) // step
    total_before_tail = step + k * step
    tail_needed = target_len - total_before_tail

    out = np.empty(target_len, dtype=np.float32)
    out[:step] = src[:step]
    if tail_needed > 0:
        out[step:total_before_tail] = np.tile(unit, k)
        out[total_before_tail:] = src[step : step + tail_needed]
    else:
        out[step:] = np.tile(unit, k)[: target_len - step]
    return out


def _slice_and_pad_chunks(
    waveform_1d: np.ndarray,
    chunk_len: int = FIXED_NUM_SAMPLES,
    fade_len: int = HANN_FADE_SAMPLES,
) -> list[tuple[np.ndarray, int]]:
    """
    Slice waveforms > 64,600 samples into non-overlapping 64,600-sample chunks.
    Applies a trailing Hann fade-out on the final partial chunk before zero-padding.
    Returns list of (padded_64600_chunk, active_sample_count).
    """
    total = int(waveform_1d.size)
    chunks: list[tuple[np.ndarray, int]] = []

    for start in range(0, total, chunk_len):
        raw_chunk = waveform_1d[start : start + chunk_len]
        rem = int(raw_chunk.size)
        if rem == chunk_len:
            chunks.append((np.ascontiguousarray(raw_chunk, dtype=np.float32), chunk_len))
        else:
            chunk_faded = raw_chunk.astype(np.float32, copy=True)
            actual_fade = min(fade_len, rem)
            if actual_fade >= 2:
                fade_out = np.hanning(actual_fade * 2)[actual_fade:].astype(np.float32)
                chunk_faded[-actual_fade:] *= fade_out
            elif actual_fade == 1:
                chunk_faded[-1] = 0.0

            padded = np.zeros(chunk_len, dtype=np.float32)
            padded[:rem] = chunk_faded
            chunks.append((padded, rem))

    return chunks


class AudioClassifier:
    """
    AASIST-L ONNX INT8 audio anti-spoofing classifier with deterministic
    acoustic (RMS + zero-crossing rate) fallback when ONNX weights are unavailable.
    """

    def __init__(
        self,
        model_path: str | os.PathLike[str] | None = DEFAULT_MODEL_PATH,
        intra_op_num_threads: int = DEFAULT_INTRA_OP_THREADS,
        spoof_threshold: float = SPOOF_DECISION_THRESHOLD,
    ) -> None:
        if (
            isinstance(intra_op_num_threads, bool)
            or not isinstance(intra_op_num_threads, int)
            or intra_op_num_threads < 1
        ):
            raise ValueError(f"intra_op_num_threads must be >= 1, got {intra_op_num_threads}")
        if (
            isinstance(spoof_threshold, bool)
            or not isinstance(spoof_threshold, (int, float, np.integer, np.floating))
            or not (0.0 <= float(spoof_threshold) <= 1.0)
        ):
            raise ValueError(f"spoof_threshold must be in [0.0, 1.0], got {spoof_threshold}")

        self.model_path: str | None = os.fspath(model_path) if model_path is not None else None
        self.intra_op_num_threads = int(intra_op_num_threads)
        self.spoof_threshold = float(spoof_threshold)
        self.session: object | None = None
        self._input_name: str = "waveform"
        self._output_name: str = "logits"
        self._using_fallback: bool = True
        self._run_lock = threading.Lock()

        self._initialize_session()

    @property
    def using_fallback(self) -> bool:
        """Whether deterministic acoustic fallback is active instead of ONNX Runtime."""
        return self._using_fallback

    def _initialize_session(self) -> None:
        if ort is None:
            logger.warning("onnxruntime is unavailable; activating deterministic acoustic fallback.")
            return

        disable_telemetry = getattr(ort, "disable_telemetry_events", None)
        if callable(disable_telemetry):
            try:
                disable_telemetry()
            except (AttributeError, RuntimeError, OSError) as exc:
                logger.debug("Unable to disable ONNX Runtime telemetry events: %s", exc)

        if not self.model_path or not os.path.isfile(self.model_path):
            logger.info(
                "AASIST-L ONNX model not found at '%s'; using deterministic acoustic fallback.",
                self.model_path,
            )
            return

        try:
            session_options = ort.SessionOptions()
            session_options.intra_op_num_threads = self.intra_op_num_threads
            session_options.inter_op_num_threads = 1
            session_options.enable_cpu_mem_arena = False
            session = ort.InferenceSession(
                self.model_path,
                sess_options=session_options,
                providers=["CPUExecutionProvider"],
            )
            inputs = session.get_inputs()
            outputs = session.get_outputs()
            if not inputs or not outputs:
                raise RuntimeError("ONNX model must define at least one input and one output tensor")
            self._input_name = str(inputs[0].name)
            self._output_name = str(outputs[0].name)
            self.session = session
            self._using_fallback = False
        except Exception as exc:
            logger.warning(
                "Unable to load ONNX model at '%s' (%s); falling back to deterministic acoustic inference.",
                self.model_path,
                exc,
            )
            self.session = None
            self._using_fallback = True

    def _infer_chunk_onnx(self, chunk_1d: np.ndarray) -> float:
        """Run AASIST-L ONNX inference on a (1, 64600) float32 tensor and return P(spoof)."""
        assert self.session is not None
        input_tensor = np.ascontiguousarray(chunk_1d.reshape(1, FIXED_NUM_SAMPLES), dtype=np.float32)
        with self._run_lock:
            outputs = self.session.run([self._output_name], {self._input_name: input_tensor})  # type: ignore[attr-defined]
        if not outputs:
            raise RuntimeError("ONNX session returned empty outputs")
        logits = np.asarray(outputs[0], dtype=np.float64).reshape(-1)
        if logits.size != 2 or not bool(np.all(np.isfinite(logits))):
            raise RuntimeError(
                f"Expected 2 finite logits [logit_spoof, logit_bonafide], got shape={logits.shape}, vals={logits}"
            )
        # AASIST logit convention: index 0 = Spoof, index 1 = Bonafide
        spoof_prob = _sigmoid(float(logits[0]) - float(logits[1]))
        return max(0.0, min(1.0, spoof_prob))

    @staticmethod
    def _infer_chunk_fallback(chunk_1d: np.ndarray, active_len: int) -> float:
        """Deterministic RMS + ZCR acoustic fallback scoring for a conditioned chunk."""
        if active_len >= HANN_FADE_SAMPLES:
            rms_slice = chunk_1d[:active_len]
            # Partial chunks (< FIXED_NUM_SAMPLES) have sample [active_len - 1] faded to 0.0;
            # exclude that forced-zero terminal sample so ZCR doesn't count a phantom sign flip.
            zcr_slice = chunk_1d[: active_len - 1] if active_len < FIXED_NUM_SAMPLES else chunk_1d
        else:
            rms_slice = chunk_1d
            zcr_slice = chunk_1d
        if _compute_rms(rms_slice) < SILENCE_RMS_THRESHOLD:
            return 0.0
        zcr = _compute_zcr(zcr_slice)
        return FALLBACK_SPOOF_PROB if zcr > FALLBACK_ZCR_THRESHOLD else FALLBACK_BONAFIDE_PROB

    def classify_waveform(self, waveform: np.ndarray, sample_rate: int = TARGET_SAMPLE_RATE) -> AudioSpoofResult:
        """
        Classify a raw audio waveform as synthetic voice clone vs bona fide speech.
        Applies RMS silence guard, duration conditioning to (1, 64600) at 16 kHz,
        Hann cross-fade repeat / multi-chunk max-pooling, and calibrated logit scoring.
        """
        try:
            samples_16k = _normalize_waveform(waveform, sample_rate)
        except MemoryError:
            raise
        except Exception as exc:
            logger.warning("Invalid audio waveform received by AudioClassifier: %s", exc)
            return AudioSpoofResult(
                is_synthetic=False,
                spoof_probability=0.0,
                bonafide_probability=0.0,
                is_speech=False,
                status="FAILED",
                inference_time_ms=0.0,
            )

        # Silence & Energy Guard
        rms = _compute_rms(samples_16k)
        if rms < SILENCE_RMS_THRESHOLD:
            return AudioSpoofResult(
                is_synthetic=False,
                spoof_probability=0.0,
                bonafide_probability=1.0,
                is_speech=False,
                status="SILENT_AUDIO",
                inference_time_ms=0.0,
            )

        # Minimum Duration Guard (< 1.0s at 16 kHz)
        num_samples = int(samples_16k.size)
        if num_samples < MIN_SPEECH_SAMPLES:
            return AudioSpoofResult(
                is_synthetic=False,
                spoof_probability=0.0,
                bonafide_probability=1.0,
                is_speech=True,
                status="INSUFFICIENT_DURATION",
                inference_time_ms=0.0,
            )

        t0 = time.perf_counter()
        try:
            if num_samples < FIXED_NUM_SAMPLES:
                chunks: list[tuple[np.ndarray, int]] = [
                    (_hann_repeat_to_fixed(samples_16k, FIXED_NUM_SAMPLES, HANN_FADE_SAMPLES), FIXED_NUM_SAMPLES)
                ]
            elif num_samples == FIXED_NUM_SAMPLES:
                chunks = [(samples_16k, FIXED_NUM_SAMPLES)]
            else:
                chunks = _slice_and_pad_chunks(samples_16k, FIXED_NUM_SAMPLES, HANN_FADE_SAMPLES)

            max_spoof_prob = 0.0
            for chunk_1d, active_len in chunks:
                if self.session is not None:
                    p_spoof = self._infer_chunk_onnx(chunk_1d)
                else:
                    p_spoof = self._infer_chunk_fallback(chunk_1d, active_len)
                max_spoof_prob = max(max_spoof_prob, p_spoof)

            spoof_prob = max(0.0, min(1.0, float(max_spoof_prob)))
            bonafide_prob = max(0.0, min(1.0, 1.0 - spoof_prob))
            is_synthetic = bool(spoof_prob > self.spoof_threshold)
            elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)

            return AudioSpoofResult(
                is_synthetic=is_synthetic,
                spoof_probability=spoof_prob,
                bonafide_probability=bonafide_prob,
                is_speech=True,
                status="OK",
                inference_time_ms=elapsed_ms,
            )
        except MemoryError:
            raise
        except Exception as exc:
            logger.error("AASIST-L inference failed: %s", exc)
            elapsed_ms = max(0.0, (time.perf_counter() - t0) * 1000.0)
            return AudioSpoofResult(
                is_synthetic=False,
                spoof_probability=0.0,
                bonafide_probability=0.0,
                is_speech=True,
                status="FAILED",
                inference_time_ms=elapsed_ms,
            )
