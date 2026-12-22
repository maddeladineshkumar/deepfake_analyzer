"""
Tier 4 Multilingual Cross-Modal Cheapfake Alignment Service
(SigLIP + Local Cosine Fallback).

Evaluates semantic alignment between visual keyframes (PIL Images) and vernacular,
English, or code-mixed text via `google/siglip-base-patch16-256-multilingual`,
enforcing a 64-token max_length guard with overlapping word chunking, L2 keyframe
pooling, calibrated temperature logit scoring, and multilingual panic keyword detection.
"""

import ctypes
import gc
import hashlib
import json
import logging
import math
import os
import struct
import threading
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from backend.app.core.errors import InvalidMediaError
from backend.app.schemas.speech_vision import CrossModalResult
from backend.app.services._image_utils import WARNINGS_LOCK, normalize_pil_mode_to_rgb
from backend.app.services._text_utils import (
    INDIC_PANIC_KEYWORDS as _INDIC_PANIC_KEYWORDS,
)
from backend.app.services._text_utils import (
    LATIN_PANIC_KEYWORDS,
    find_panic_keywords,
    is_unicode_word_char,
    normalize_search_text,
)

try:
    import torch
    from transformers import AutoConfig, AutoModel, AutoProcessor
except ImportError:  # pragma: no cover - runtime guard if torch/transformers missing
    torch = None  # type: ignore[assignment]
    AutoConfig = None  # type: ignore[assignment,misc]
    AutoModel = None  # type: ignore[assignment,misc]
    AutoProcessor = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME: str = "google/siglip-base-patch16-256-multilingual"
SIGLIP_MAX_LENGTH: int = 64
CHUNK_WORD_THRESHOLD: int = 50
CHUNK_SIZE_WORDS: int = 40
CHUNK_OVERLAP_WORDS: int = 10
SIGLIP_SCALE: float = 40.0
SIGLIP_BIAS: float = -1.6
OOC_SIMILARITY_THRESHOLD: float = 0.45
EMBEDDING_DIM: int = 768
MAX_IMAGE_PIXELS: int = 50_000_000
MAX_IMAGE_DIMENSION: int = 12_000

PANIC_KEYWORDS: list[str] = list(LATIN_PANIC_KEYWORDS)
INDIC_PANIC_KEYWORDS: list[str] = list(_INDIC_PANIC_KEYWORDS)

# Shared semantic-visual vocabulary groups for deterministic local cosine fallback
_VEGETATION_TERMS: frozenset[str] = frozenset(
    {
        "park", "parks", "garden", "gardens", "tree", "trees", "green", "grass",
        "forest", "leaf", "leaves", "sunny", "nature", "outdoor", "outdoors",
        "community", "afternoon", "morning", "picnic", "lawn", "flower", "flowers",
        "beautiful", "local", "field", "farm", "greenery", "bagicha", "ped", "hara",
        "पार्क", "पेड़", "बगीचा", "बाग", "झाड", "झाडे", "हरा", "हिरवा", "जंगल",
        "பூங்கா", "மரம்", "மரங்கள்", "பசுமை", "பசுமையான", "காடு", "தோட்டம்",
        "పార్క్", "చెట్టు", "చెట్లు", "పచ్చని", "తోట", "అడవి",
        "পার্ক", "গাছ", "সবুজ", "বাগান", "জঙ্গল",
        "ಉದ್ಯಾನ", "ಉದ್ಯಾನವನ", "ಮರ", "ಮರಗಳು", "ಹಸಿರು", "ತೋಟ",
    }
)
_SKY_WATER_TERMS: frozenset[str] = frozenset(
    {
        "sky", "water", "river", "lake", "sea", "ocean", "flood", "rain",
        "blue", "cloud", "clouds", "beach", "boat", "pond", "canal",
        "barish", "pani", "पानी", "नदी", "बाढ़", "आसमान", "पाऊस", "पूर",
        "வானம்", "தண்ணீர்", "நீர்", "ஆறு", "நதி", "வெள்ளம்", "மழை", "கடல்", "ஏரி",
        "ఆకాశం", "నీరు", "నది", "వరద", "వర్షం", "సముద్రం",
        "আকাশ", "জল", "পানি", "নদী", "বন্যা", "বৃষ্টি", "সমুদ্র",
        "ಆಕಾಶ", "ನೀರು", "ನದಿ", "ಪ್ರವಾಹ", "ಮಳೆ", "ಸಮುದ್ರ",
    }
)
_INDOOR_INFRA_TERMS: frozenset[str] = frozenset(
    {
        "cctv", "hallway", "entrance", "camera", "footage", "building", "street",
        "road", "office", "room", "market", "station", "school", "hospital",
        "traffic", "corridor", "gate", "shop", "vegetables", "store", "home",
        "सड़क", "बाजार", "स्कूल", "स्टेशन", "रस्ता", "शाळा", "रुग्णालय",
        "சாலை", "தெரு", "சந்தை", "பள்ளி", "மருத்துவமனை", "நிலையம்", "கட்டிடம்",
        "రోడ్డు", "వీధి", "మార్కెట్", "పాఠశాల", "ఆసుపత్రి", "స్టేషన్",
        "রাস্তা", "বাজার", "স্কুল", "বিদ্যালয়", "হাসপাতাল", "স্টেশন",
        "ರಸ್ತೆ", "ಬೀದಿ", "ಮಾರುಕಟ್ಟೆ", "ಶಾಲೆ", "ಆಸ್ಪತ್ರೆ", "ನಿಲ್ದಾಣ",
    }
)
_FIRE_WARM_TERMS: frozenset[str] = frozenset(
    {
        "fire", "flame", "flames", "smoke", "burn", "burning", "blaze", "wildfire",
        "sunset", "aag", "drill", "आग", "धुआं", "ज्वाला",
        "தீ", "நெருப்பு", "புகை",
        "మంట", "మంటలు", "అగ్ని", "పొగ",
        "আগুন", "ধোঁয়া",
        "ಬೆಂಕಿ", "ಹೊಗೆ",
    }
)
_CHAOS_PANIC_TERMS: frozenset[str] = frozenset(
    {
        "curfew", "bomb", "bombs", "bombing", "kidnapping", "kidnap", "riot", "riots",
        "danga", "bacha", "bachha", "chor", "blast", "blasts", "explosion", "emergency",
        "attack", "attacks", "khatra", "police", "warning", "144", "urgent",
        "danger", "dangerous", "violence", "violent", "clash", "siren", "army",
        "band", "gang", "alert",
        "दंगा", "बम", "खतरा", "पुलिस", "चेतावनी", "कर्फ्यू", "आपातकाल", "हमला", "अपहरण", "धोका", "अफवा",
        "ஊரடங்கு", "குண்டு", "வெடிகுண்டு", "கலவரம்", "அவசரம்", "தாக்குதல்", "அபாயம்", "காவல்துறை", "போலீஸ்", "எச்சரிக்கை",
        "కర్ఫ్యూ", "బాంబు", "అల్లర్లు", "అత్యవసర", "దాడి", "ప్రమాదం", "పోలీసులు", "హెచ్చరిక",
        "কারফিউ", "বোমা", "দাঙ্গা", "জরুরি", "হামলা", "বিপদ", "পুলিশ", "সতর্কতা",
        "ಕರ್ಫ್ಯೂ", "ಬಾಂಬ್", "ಗಲಭೆ", "ತುರ್ತು", "ದಾಳಿ", "ಅಪಾಯ", "ಪೊಲೀಸ್", "ಎಚ್ಚರಿಕೆ",
    }
)
_CALM_PLEASANT_TERMS: frozenset[str] = frozenset(
    {
        "sunny", "beautiful", "pleasant", "peaceful", "calm", "happy", "local",
        "community", "park", "family", "friends", "vegetables", "market",
        "afternoon", "morning", "entrance", "hallway", "cctv", "footage",
        "शांत", "सुंदर", "परिवार", "कुटुंब",
        "அமைதி", "அழகான", "குடும்பம்",
        "ప్రశాంతమైన", "అందమైన", "కుటుంబం",
        "শান্ত", "সুন্দর", "পরিবার",
        "ಶಾಂತ", "ಸುಂದರ", "ಸುಂದರವಾದ", "ಕುಟುಂಬ",
    }
)
_PROTOBUF_LOAD_LOCK = threading.Lock()
_TORCH_THREADS_LOCK = threading.Lock()
_TORCH_INTEROP_CONFIGURED = False
_TOKEN_EMB_KEY = "text_model.embeddings.token_embedding.weight"
_LOW_RAM_EMB_THRESHOLD_BYTES = 16 * 1024 * 1024
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024


def configure_torch_threads(
    num_threads: int = 2,
    num_interop_threads: int = 1,
) -> None:
    """Cap PyTorch CPU intra-op and inter-op threads safely (idempotent for interop)."""
    global _TORCH_INTEROP_CONFIGURED
    if torch is None:
        return
    if num_threads >= 1:
        torch.set_num_threads(int(num_threads))
    with _TORCH_THREADS_LOCK:
        if not _TORCH_INTEROP_CONFIGURED and num_interop_threads >= 1:
            try:
                torch.set_num_interop_threads(int(num_interop_threads))
                _TORCH_INTEROP_CONFIGURED = True
            except RuntimeError as exc:
                logger.debug("Skipping torch.set_num_interop_threads (%s).", exc)
                _TORCH_INTEROP_CONFIGURED = True


def _trim_glibc_heap() -> None:
    """Ask glibc to release freed top-of-heap arenas back to the OS (Linux no-op elsewhere)."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)
    except OSError:
        pass


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    """Read the JSON header and payload base offset of a safetensors file."""
    with path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header in {path}")
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"Safetensors header too large ({header_len} bytes) in {path}"
            )
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors metadata in {path}")
    return 8 + header_len, json.loads(header_bytes.decode("utf-8"))


def _resolve_local_safetensors(model_name: str, local_files_only: bool) -> Path | None:
    """Resolve `model.safetensors` for a local directory or cached HF repo."""
    candidate_dir = Path(model_name)
    if candidate_dir.is_dir():
        sf = candidate_dir / "model.safetensors"
        return sf if sf.is_file() else None
    try:
        from huggingface_hub import hf_hub_download

        resolved = hf_hub_download(
            repo_id=model_name,
            filename="model.safetensors",
            local_files_only=local_files_only,
        )
        sf = Path(resolved)
        return sf if sf.is_file() else None
    except Exception:  # noqa: BLE001
        return None


def _materialize_meta_buffers(module: Any) -> None:
    """Replace any non-persistent meta buffers (e.g., position_ids) on CPU."""
    assert torch is not None
    for name, buf in list(module.named_buffers()):
        if buf.device.type != "meta":
            continue
        parts = name.split(".")
        target = module
        for part in parts[:-1]:
            target = getattr(target, part)
        leaf = parts[-1]
        if leaf == "position_ids":
            target.register_buffer(
                leaf,
                torch.arange(buf.shape[-1], dtype=buf.dtype).expand(buf.shape).clone(),
                persistent=False,
            )
        else:
            target.register_buffer(
                leaf,
                torch.zeros(buf.shape, dtype=buf.dtype),
                persistent=False,
            )


def _create_pread_embedding_class() -> type[Any]:
    """Lazily define torch.nn.Module subclass backed by stateless os.pread lookups."""
    assert torch is not None

    _dtype_map: dict[str, tuple[Any, int]] = {
        "F32": (torch.float32, 4),
        "BF16": (torch.bfloat16, 2),
        "F16": (torch.float16, 2),
    }

    class _PreadTokenEmbedding(torch.nn.Module):
        """
        Read only the requested token embedding rows from `model.safetensors`
        via stateless `os.pread`, avoiding a resident 768 MiB fp32 table and
        avoiding persistent mmap page-cache bloat.
        """

        def __init__(
            self,
            safetensors_path: Path,
            base_offset: int,
            meta: dict[str, Any],
            out_dtype: Any,
        ) -> None:
            super().__init__()
            dtype_str = str(meta["dtype"])
            if dtype_str not in _dtype_map:
                raise ValueError(f"Unsupported embedding dtype: {dtype_str}")
            src_dtype, elem_bytes = _dtype_map[dtype_str]
            shape = meta["shape"]
            self.num_embeddings = int(shape[0])
            self.embedding_dim = int(shape[1])
            self._src_dtype = src_dtype
            self._out_dtype = out_dtype
            self._row_bytes = self.embedding_dim * elem_bytes
            self._tensor_offset = base_offset + int(meta["data_offsets"][0])
            self._fd = os.open(str(safetensors_path), os.O_RDONLY)

        def close(self) -> None:
            if getattr(self, "_fd", -1) >= 0:
                try:
                    os.close(self._fd)
                except OSError:
                    pass
                self._fd = -1

        def __del__(self) -> None:
            self.close()

        def forward(self, input_ids: Any) -> Any:
            if self._fd < 0:
                raise OSError("Token embedding file descriptor is closed")
            if input_ids.numel() == 0:
                return torch.empty(
                    (*input_ids.shape, self.embedding_dim), dtype=self._out_dtype
                )
            flat_ids = input_ids.reshape(-1).to(dtype=torch.long).tolist()
            rows_buf = bytearray(len(flat_ids) * self._row_bytes)
            cache_rows: dict[int, bytes] = {}
            for pos, raw_idx in enumerate(flat_ids):
                idx = int(raw_idx)
                if idx < 0 or idx >= self.num_embeddings:
                    raise IndexError(
                        f"Token id {idx} out of range [0, {self.num_embeddings})"
                    )
                row = cache_rows.get(idx)
                if row is None:
                    row = os.pread(
                        self._fd,
                        self._row_bytes,
                        self._tensor_offset + idx * self._row_bytes,
                    )
                    if len(row) != self._row_bytes:
                        raise OSError(
                            f"Short pread for token id {idx}: {len(row)}/{self._row_bytes}"
                        )
                    cache_rows[idx] = row
                start = pos * self._row_bytes
                rows_buf[start : start + self._row_bytes] = row
            tensor = torch.frombuffer(rows_buf, dtype=self._src_dtype).reshape(
                *input_ids.shape, self.embedding_dim
            )
            return tensor.to(dtype=self._out_dtype)

    return _PreadTokenEmbedding


def _load_siglip_low_ram(
    model_name: str,
    local_files_only: bool,
    target_dtype: Any,
    lazy_text_tower: bool,
    lazy_vision_tower: bool = False,
) -> tuple[Any, Path | None, Any | None]:
    """
    Load SigLIP directly on `meta` device, bind the huge multilingual token
    embedding table to stateless `os.pread`, and materialize remaining weights
    in `target_dtype` (default `bfloat16`). Returns `(model, sf_path, dtype)`
    or `(None, None, None)` if low-RAM path does not apply.
    """
    assert AutoConfig is not None and AutoModel is not None and torch is not None
    sf_path = _resolve_local_safetensors(model_name, local_files_only)
    if sf_path is None:
        return None, None, None

    try:
        from safetensors import safe_open

        base_offset, header = _read_safetensors_header(sf_path)
    except Exception as exc:  # noqa: BLE001
        logger.debug("Low-RAM safetensors header probe skipped (%s).", exc)
        return None, None, None

    emb_meta = header.get(_TOKEN_EMB_KEY)
    if not isinstance(emb_meta, dict):
        return None, None, None
    data_offsets = emb_meta.get("data_offsets")
    if not isinstance(data_offsets, list) or len(data_offsets) != 2:
        return None, None, None
    emb_bytes = int(data_offsets[1]) - int(data_offsets[0])
    if emb_bytes < _LOW_RAM_EMB_THRESHOLD_BYTES:
        return None, None, None

    cfg = AutoConfig.from_pretrained(model_name, local_files_only=local_files_only)
    with torch.device("meta"):
        model = AutoModel.from_config(cfg).eval()

    pread_cls = _create_pread_embedding_class()
    pread_emb = pread_cls(sf_path, base_offset, emb_meta, out_dtype=target_dtype)
    try:
        model.text_model.embeddings.token_embedding = pread_emb

        state_dict: dict[str, Any] = {}
        with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
            for key in sf.keys():  # noqa: SIM118 - safe_open is not iterable
                if key == _TOKEN_EMB_KEY:
                    continue
                if lazy_text_tower and key.startswith("text_model."):
                    continue
                if lazy_vision_tower and key.startswith("vision_model."):
                    continue
                tensor = sf.get_tensor(key)
                if tensor.is_floating_point():
                    state_dict[key] = tensor.to(dtype=target_dtype)
                else:
                    state_dict[key] = tensor.clone()

        if state_dict:
            model.load_state_dict(state_dict, strict=False, assign=True)
        del state_dict
        _materialize_meta_buffers(model)
    except Exception:
        pread_emb.close()
        raise
    gc.collect()
    _trim_glibc_heap()
    return model, sf_path, target_dtype


def _sigmoid(x: float) -> float:
    """Numerically stable scalar sigmoid function."""
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _calibrate_similarity(raw_cosine: float) -> float:
    """Apply linear temperature logit scaling: sigmoid(d * SIGLIP_SCALE + SIGLIP_BIAS)."""
    logit = float(raw_cosine) * SIGLIP_SCALE + SIGLIP_BIAS
    return max(0.0, min(1.0, _sigmoid(logit)))


def _ensure_rgb(image: Image.Image) -> Image.Image:
    """
    Validate PIL Image (dimensions/pixel cap, full decompression, EXIF orientation)
    and normalize any color mode safely to 8-bit RGB.
    """
    if not isinstance(image, Image.Image):
        raise InvalidMediaError(
            message="Invalid keyframe input; expected PIL.Image.Image instance",
            detail=f"Received type: {type(image).__name__}",
        )

    width, height = image.size
    if width <= 0 or height <= 0:
        raise InvalidMediaError(
            message=f"Invalid keyframe dimensions ({width}x{height})",
            detail=f"width={width}, height={height}",
        )
    if (
        max(width, height) > MAX_IMAGE_DIMENSION
        or (width * height) > MAX_IMAGE_PIXELS
    ):
        raise InvalidMediaError(
            message=(
                f"Keyframe dimensions ({width}x{height}) exceed maximum allowed pixel "
                f"budget ({MAX_IMAGE_PIXELS} pixels / {MAX_IMAGE_DIMENSION} px side)"
            ),
            detail=f"width={width}, height={height}",
        )

    pil_pixel_limit = Image.MAX_IMAGE_PIXELS
    needs_bomb_guard = (
        pil_pixel_limit is not None and (width * height) > pil_pixel_limit
    )
    try:
        if needs_bomb_guard:
            with WARNINGS_LOCK, warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                image.load()
        else:
            image.load()
    except MemoryError:
        raise
    except Exception as exc:
        raise InvalidMediaError(
            message=f"Corrupt or unreadable keyframe image: {exc}",
            detail=str(exc),
        ) from exc

    try:
        if image.getexif().get(274, 1) != 1:
            transposed = ImageOps.exif_transpose(image)
            if transposed is not None:
                image = transposed
    except Exception as exif_exc:  # noqa: BLE001
        logger.debug("EXIF orientation transpose skipped (%s).", exif_exc)

    return normalize_pil_mode_to_rgb(image)


def _chunk_text_for_siglip(
    text: str,
    word_threshold: int = CHUNK_WORD_THRESHOLD,
    chunk_words: int = CHUNK_SIZE_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> list[str]:
    """
    Guard against SigLIP's 64-token truncation limit.
    Texts exceeding `word_threshold` (50) words are split into `chunk_words` (40)
    word segments with `overlap_words` (10) word overlap.
    """
    words = text.split()
    if not words:
        return []
    if len(words) <= word_threshold:
        return [" ".join(words)]

    stride = max(1, chunk_words - overlap_words)
    chunks: list[str] = []
    start = 0
    total = len(words)
    while start < total:
        end = min(total, start + chunk_words)
        chunks.append(" ".join(words[start:end]))
        if end >= total:
            break
        start += stride
    return chunks


def _l2_normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize a 1-D vector or 2-D row matrix safely without NaN."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        if not math.isfinite(norm) or norm <= 1e-12:
            return np.zeros_like(arr, dtype=np.float64)
        return arr / norm

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    valid = (norms > 1e-12) & np.isfinite(norms)
    safe_norms = np.where(valid, norms, 1.0)
    normalized = arr / safe_norms
    return np.where(valid, normalized, 0.0)


def _pool_keyframe_embeddings(image_vectors: np.ndarray) -> np.ndarray:
    """
    Compute per-keyframe L2-normalized embeddings e_{v,i} = v_i / ||v_i||_2,
    average across keyframes, and re-normalize to unit length.
    """
    matrix = np.atleast_2d(np.asarray(image_vectors, dtype=np.float64))
    per_frame_norm = _l2_normalize_rows(matrix)
    mean_vec = np.mean(per_frame_norm, axis=0)
    return _l2_normalize_rows(mean_vec)


def _normalize_search_text(text: str) -> str:
    """Normalize stylized Unicode (NFKC) and strip invisible zero-width obfuscators."""
    return normalize_search_text(text)


def _find_panic_keywords(text: str) -> list[str]:
    """Find all Latin/Hinglish and native Indic panic keywords present in text."""
    return find_panic_keywords(text)


def _project_image_local(img: Image.Image) -> np.ndarray:
    """
    Deterministic local 768-D visual feature projection for offline fallback.
    Captures color dominance, luminance, edge density, and spatial patches.
    """
    detail_img = img.resize((128, 128), Image.Resampling.NEAREST)
    arr = np.asarray(detail_img, dtype=np.float64) / 255.0

    mean_r = float(np.mean(arr[:, :, 0]))
    mean_g = float(np.mean(arr[:, :, 1]))
    mean_b = float(np.mean(arr[:, :, 2]))
    luma = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    mean_luma = float(np.mean(luma))
    luma_std = float(np.std(luma))

    dx = np.abs(np.diff(luma, axis=1))
    dy = np.abs(np.diff(luma, axis=0))
    edge_density = float(0.5 * (np.mean(dx) + np.mean(dy)))

    max_ch = float(np.mean(np.max(arr, axis=2)))
    min_ch = float(np.mean(np.min(arr, axis=2)))
    saturation = max_ch - min_ch

    green_excess = max(0.0, mean_g - 0.5 * (mean_r + mean_b))
    blue_excess = max(0.0, mean_b - 0.5 * (mean_r + mean_g))
    warm_excess = max(0.0, mean_r - mean_b)

    vec = np.zeros(EMBEDDING_DIM, dtype=np.float64)

    veg_score = min(1.0, green_excess * 2.5) * (1.0 - min(0.7, edge_density * 2.0))
    vec[0:8] = veg_score

    sky_score = min(1.0, blue_excess * 2.4)
    vec[8:16] = sky_score

    neutral_score = max(0.0, 1.0 - saturation * 2.0) * min(1.0, 0.35 + mean_luma)
    vec[16:24] = 0.5 * neutral_score + 0.3 * sky_score

    bright_warm = (
        warm_excess
        * max(0.0, mean_luma - 0.35)
        * min(1.0, edge_density * 4.0 + luma_std * 3.0)
    )
    vec[24:32] = min(1.0, bright_warm * 3.0)

    chaos_energy = min(1.0, edge_density * 3.0 + luma_std * 2.5)
    vec[32:48] = (chaos_energy - 0.45) * 0.9

    calm_score = (
        max(0.0, 1.0 - edge_density * 3.0)
        * (0.35 + 0.65 * max(green_excess, blue_excess, 0.25))
        * (1.0 - min(1.0, max(0.0, (chaos_energy - 0.35) * 2.0)))
    )
    vec[48:56] = calm_score

    grid = (
        np.asarray(
            img.resize((8, 8), Image.Resampling.BILINEAR),
            dtype=np.float64,
        ).reshape(-1)
        / 255.0
    )
    centered_grid = grid - float(np.mean(grid))
    vec[64 : 64 + centered_grid.size] = centered_grid * 0.35

    return _l2_normalize_rows(vec)


def _hash_feature_into_vec(vec: np.ndarray, key: str, weight: float = 0.25) -> None:
    """Deterministically hash a token or character n-gram into vec[416:EMBEDDING_DIM]."""
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    idx = 416 + (int.from_bytes(digest[:4], "little") % (EMBEDDING_DIM - 416))
    sign = 1.0 if (digest[4] & 1) else -1.0
    vec[idx] += sign * weight


def _tokenize_unicode(text: str) -> list[str]:
    """
    Tokenize text into words preserving Unicode combining marks (Indic vowel
    signs/matras in categories Mn/Mc/Me) alongside letters and digits.
    """
    tokens: list[str] = []
    current: list[str] = []
    for ch in _normalize_search_text(text).lower():
        if is_unicode_word_char(ch):
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current.clear()
    if current:
        tokens.append("".join(current))
    return tokens


def _project_text_local(text: str) -> np.ndarray:
    """
    Deterministic local 768-D text feature projection into semantic-visual space.
    Supports English, Romanized Hinglish, and Indic Unicode scripts.
    """
    tokens = _tokenize_unicode(text)
    vec = np.zeros(EMBEDDING_DIM, dtype=np.float64)

    if tokens:
        tok_set = set(tokens)
        n_tok = float(len(tokens))

        veg_hits = sum(1 for t in tokens if t in _VEGETATION_TERMS)
        sky_hits = sum(1 for t in tokens if t in _SKY_WATER_TERMS)
        infra_hits = sum(1 for t in tokens if t in _INDOOR_INFRA_TERMS)
        fire_hits = sum(1 for t in tokens if t in _FIRE_WARM_TERMS)
        chaos_hits = sum(1 for t in tokens if t in _CHAOS_PANIC_TERMS)
        calm_hits = sum(1 for t in tokens if t in _CALM_PLEASANT_TERMS)

        norm_text = " ".join(tokens)
        if "bacha chor" in norm_text:
            chaos_hits += 2
        if (
            "jaldi share karo" in norm_text
            or "dhyan se suno" in norm_text
            or "schools band" in norm_text
        ):
            chaos_hits += 1

        vec[0:8] = min(1.0, veg_hits / max(1.0, min(n_tok, 4.0)))
        vec[8:16] = min(1.0, sky_hits / max(1.0, min(n_tok, 4.0)))
        vec[16:24] = min(1.0, infra_hits / max(1.0, min(n_tok, 4.0)))
        vec[24:32] = min(1.0, fire_hits / max(1.0, min(n_tok, 3.0)))
        vec[32:48] = min(1.0, chaos_hits / max(1.0, min(n_tok, 3.0)))
        if chaos_hits == 0:
            vec[48:56] = min(
                1.0, max(0.15, calm_hits / max(1.0, min(n_tok, 4.0)))
            )

        for tok in tok_set:
            _hash_feature_into_vec(vec, tok, weight=0.25)
            if not tok.isascii():
                if len(tok) <= 3:
                    _hash_feature_into_vec(vec, f"g:{tok}", weight=0.18)
                else:
                    for idx_c in range(len(tok) - 2):
                        _hash_feature_into_vec(
                            vec, f"g:{tok[idx_c : idx_c + 3]}", weight=0.12
                        )
    else:
        for idx_c in range(max(1, len(text) - 2)):
            _hash_feature_into_vec(vec, text[idx_c : idx_c + 3], weight=0.25)

    return _l2_normalize_rows(vec)


def _load_siglip_processor(model_name: str, load_kwargs: dict[str, Any]) -> Any:
    """
    Load AutoProcessor with automatic fallback to transformers' internal protobuf
    definitions if sentencepiece's compiled protobuf gencode conflicts with runtime.
    """
    assert AutoProcessor is not None
    try:
        return AutoProcessor.from_pretrained(model_name, **load_kwargs)
    except Exception as exc:
        msg_lower = str(exc).lower()
        if (
            "sentencepiece_model" not in msg_lower
            and "protobuf" not in msg_lower
            and type(exc).__name__ != "VersionError"
        ):
            raise
        from transformers.models.siglip import tokenization_siglip as siglip_tok
        from transformers.utils import sentencepiece_model_pb2_new

        slow_kwargs = {**load_kwargs, "use_fast": False}
        with _PROTOBUF_LOAD_LOCK:
            orig_import_pb = siglip_tok.import_protobuf
            siglip_tok.import_protobuf = (
                lambda error_message="": sentencepiece_model_pb2_new
            )
            try:
                return AutoProcessor.from_pretrained(model_name, **slow_kwargs)
            finally:
                siglip_tok.import_protobuf = orig_import_pb


class CrossModalService:
    """
    Multilingual SigLIP Cross-Modal Alignment engine with 64-token chunking guard,
    L2 keyframe pooling, calibrated temperature scaling, and local cosine fallback.
    """

    def __init__(
        self,
        model_name: str | None = DEFAULT_MODEL_NAME,
        local_files_only: bool | None = None,
        ooc_threshold: float = OOC_SIMILARITY_THRESHOLD,
        quantize_int8: bool = False,
        low_memory: bool = True,
        lazy_text_tower: bool = False,
        lazy_vision_tower: bool = False,
        torch_num_threads: int | None = None,
        torch_num_interop_threads: int | None = None,
    ) -> None:
        if (
            isinstance(ooc_threshold, bool)
            or not isinstance(ooc_threshold, (int, float, np.integer, np.floating))
            or not (0.0 <= float(ooc_threshold) <= 1.0)
        ):
            raise ValueError(
                f"ooc_threshold must be in [0.0, 1.0], got {ooc_threshold}"
            )
        if model_name is not None and (
            not isinstance(model_name, str) or not model_name.strip()
        ):
            raise ValueError("model_name must be None or a non-empty string")

        self.model_name: str | None = (
            model_name.strip() if model_name is not None else None
        )
        if local_files_only is None:
            allow_dl = os.environ.get(
                "PANIC_SHIELD_ALLOW_HF_DOWNLOAD", ""
            ).strip().lower() in ("1", "true", "yes")
            self.local_files_only: bool = not allow_dl
        else:
            self.local_files_only = bool(local_files_only)

        self.ooc_threshold: float = float(ooc_threshold)
        self.quantize_int8: bool = bool(quantize_int8)
        self.low_memory: bool = bool(low_memory)
        self.lazy_text_tower: bool = bool(lazy_text_tower)
        self.lazy_vision_tower: bool = bool(lazy_vision_tower)
        self.torch_num_threads: int | None = torch_num_threads
        self.torch_num_interop_threads: int | None = torch_num_interop_threads
        self._lock = threading.Lock()
        self.processor: Any | None = None
        self.model: Any | None = None
        self._safetensors_path: Path | None = None
        self._model_dtype: Any | None = None
        self._using_fallback: bool = True

        self._initialize_model()

    def close(self) -> None:
        """Deterministically close any open pread token embedding file descriptor."""
        model = self.model
        if model is None:
            return
        text_model = getattr(model, "text_model", None)
        embeddings = getattr(text_model, "embeddings", None)
        token_emb = getattr(embeddings, "token_embedding", None)
        close_fn = getattr(token_emb, "close", None)
        if callable(close_fn):
            close_fn()

    @property
    def using_fallback(self) -> bool:
        """Whether local cosine fallback is active instead of SigLIP."""
        return self._using_fallback

    def _initialize_model(self) -> None:
        if self.model_name is None:
            logger.info(
                "CrossModalService initialized without model weights; "
                "using local cosine fallback."
            )
            return
        if AutoProcessor is None or AutoModel is None or torch is None:
            logger.warning(
                "transformers/torch unavailable; activating local cosine fallback."
            )
            return

        if self.torch_num_threads is not None or self.torch_num_interop_threads is not None:
            configure_torch_threads(
                num_threads=self.torch_num_threads if self.torch_num_threads is not None else 2,
                num_interop_threads=(
                    self.torch_num_interop_threads
                    if self.torch_num_interop_threads is not None
                    else 1
                ),
            )

        load_kwargs: dict[str, Any] = {}
        if self.local_files_only:
            load_kwargs["local_files_only"] = True

        try:
            processor = _load_siglip_processor(self.model_name, load_kwargs)
            model: Any | None = None
            sf_path: Path | None = None
            model_dtype: Any | None = None

            if self.low_memory and not self.quantize_int8:
                model, sf_path, model_dtype = _load_siglip_low_ram(
                    self.model_name,
                    local_files_only=self.local_files_only,
                    target_dtype=torch.bfloat16,
                    lazy_text_tower=self.lazy_text_tower,
                    lazy_vision_tower=self.lazy_vision_tower,
                )

            if model is None:
                model = AutoModel.from_pretrained(self.model_name, **load_kwargs)
                model.eval()
                if self.quantize_int8 and isinstance(model, torch.nn.Module):
                    try:
                        model = torch.ao.quantization.quantize_dynamic(
                            model, {torch.nn.Linear}, dtype=torch.qint8
                        )
                    except Exception as q_exc:  # noqa: BLE001
                        logger.debug(
                            "SigLIP dynamic INT8 quantization skipped (%s).", q_exc
                        )
            self.processor = processor
            self.model = model
            self._safetensors_path = sf_path
            self._model_dtype = model_dtype
            self._using_fallback = False
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Unable to load SigLIP model '%s' (%s); "
                "using local cosine feature projection fallback.",
                self.model_name,
                exc,
            )
            self.processor = None
            self.model = None
            self._safetensors_path = None
            self._model_dtype = None
            self._using_fallback = True

    def _load_tower_weights(self, prefix: str, loaded_keys: list[str]) -> None:
        """
        Materialize `<prefix>*` weights (excluding token_embedding) directly onto
        the model from safetensors, avoiding a duplicate full state_dict copy.
        Appends each assigned key to `loaded_keys` as it is loaded so callers
        can release partial loads on exception.
        """
        assert (
            torch is not None
            and self.model is not None
            and self._safetensors_path is not None
        )
        from safetensors import safe_open

        target_dtype = self._model_dtype or torch.bfloat16
        with safe_open(str(self._safetensors_path), framework="pt", device="cpu") as sf:
            for key in sf.keys():  # noqa: SIM118 - safe_open is not iterable
                if key == _TOKEN_EMB_KEY or not key.startswith(prefix):
                    continue
                parts = key.split(".")
                parent = self.model
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                leaf = parts[-1]
                existing = getattr(parent, leaf, None)
                tensor = sf.get_tensor(key)
                materialized = (
                    tensor.to(dtype=target_dtype)
                    if tensor.is_floating_point()
                    else tensor.clone()
                )
                del tensor
                if existing is None or isinstance(existing, torch.nn.Parameter):
                    setattr(
                        parent,
                        leaf,
                        torch.nn.Parameter(materialized, requires_grad=False),
                    )
                    loaded_keys.append(key)
                else:
                    parent.register_buffer(leaf, materialized, persistent=False)
        tower_name = prefix.rstrip(".")
        tower = getattr(self.model, tower_name, None)
        if tower is not None:
            _materialize_meta_buffers(tower)

    def _release_tower_weights(self, loaded_keys: list[str]) -> None:
        """Return lazy tower parameters back to `meta` device to free RSS."""
        assert torch is not None and self.model is not None
        for key in loaded_keys:
            parts = key.split(".")
            parent = self.model
            for part in parts[:-1]:
                parent = getattr(parent, part)
            leaf = parts[-1]
            param = getattr(parent, leaf, None)
            if param is not None and isinstance(param, torch.nn.Parameter):
                setattr(
                    parent,
                    leaf,
                    torch.nn.Parameter(
                        torch.empty(param.shape, dtype=param.dtype, device="meta"),
                        requires_grad=False,
                    ),
                )
        loaded_keys.clear()
        gc.collect()
        _trim_glibc_heap()

    def _encode_siglip(
        self,
        keyframes: list[Image.Image],
        chunks: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute SigLIP image and text embeddings via torch.inference_mode()."""
        assert (
            self.processor is not None
            and self.model is not None
            and torch is not None
        )
        with self._lock, torch.inference_mode():
            image_inputs = self.processor(
                images=keyframes, return_tensors="pt"
            )
            if self._model_dtype is not None:
                image_inputs = {
                    k: (
                        v.to(dtype=self._model_dtype)
                        if hasattr(v, "is_floating_point") and v.is_floating_point()
                        else v
                    )
                    for k, v in image_inputs.items()
                }
            lazy_vision_keys: list[str] = []
            try:
                if self.lazy_vision_tower and self._safetensors_path is not None:
                    self._load_tower_weights("vision_model.", lazy_vision_keys)
                image_features = self.model.get_image_features(**image_inputs)
            finally:
                if lazy_vision_keys:
                    self._release_tower_weights(lazy_vision_keys)

            text_inputs = self.processor(
                text=chunks,
                max_length=64,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )
            lazy_text_keys: list[str] = []
            try:
                if self.lazy_text_tower and self._safetensors_path is not None:
                    self._load_tower_weights("text_model.", lazy_text_keys)
                text_features = self.model.get_text_features(**text_inputs)
            finally:
                if lazy_text_keys:
                    self._release_tower_weights(lazy_text_keys)

        img_np = (
            image_features.detach()
            .to(dtype=torch.float32, device="cpu")
            .numpy()
            .astype(np.float64, copy=False)
        )
        txt_np = (
            text_features.detach()
            .to(dtype=torch.float32, device="cpu")
            .numpy()
            .astype(np.float64, copy=False)
        )
        return img_np, txt_np

    @staticmethod
    def _encode_local(
        keyframes: list[Image.Image],
        chunks: list[str],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute deterministic local cosine features for images and chunks."""
        img_vecs = np.vstack([_project_image_local(kf) for kf in keyframes])
        txt_vecs = np.vstack([_project_text_local(chunk) for chunk in chunks])
        return img_vecs, txt_vecs

    def evaluate_alignment(
        self,
        keyframes: Iterable[Image.Image],
        text: str,
    ) -> CrossModalResult:
        """
        Evaluate cross-modal alignment between RGB keyframes and text.
        Applies unimodal skip guard, 64-token chunking for >50 word texts,
        L2 keyframe pooling, calibrated sigmoid scaling, and panic keywords.
        """
        if (
            keyframes is None
            or text is None
            or not isinstance(text, str)
            or not text.strip()
        ):
            return CrossModalResult(
                is_out_of_context=False,
                calibrated_similarity=None,
                raw_similarity=None,
                has_panic_keywords=False,
                matched_keywords=[],
                status="SKIPPED_UNIMODAL",
            )

        if isinstance(keyframes, (str, bytes, bytearray, dict, Image.Image)):
            raise InvalidMediaError(
                message="Invalid keyframes container; expected a sequence of PIL.Image.Image",
                detail=f"Received type: {type(keyframes).__name__}",
            )
        try:
            kf_list = list(keyframes) if not isinstance(keyframes, list) else keyframes
        except TypeError as exc:
            raise InvalidMediaError(
                message="Invalid keyframes input; expected an iterable of PIL.Image.Image",
                detail=str(exc),
            ) from exc
        if len(kf_list) == 0:
            return CrossModalResult(
                is_out_of_context=False,
                calibrated_similarity=None,
                raw_similarity=None,
                has_panic_keywords=False,
                matched_keywords=[],
                status="SKIPPED_UNIMODAL",
            )

        normalized_keyframes = [_ensure_rgb(kf) for kf in kf_list]
        chunks = _chunk_text_for_siglip(text)
        if not chunks:
            return CrossModalResult(
                is_out_of_context=False,
                calibrated_similarity=None,
                raw_similarity=None,
                has_panic_keywords=False,
                matched_keywords=[],
                status="SKIPPED_UNIMODAL",
            )

        matched_keywords = _find_panic_keywords(text)
        has_panic = len(matched_keywords) > 0

        try:
            if self.model is not None and self.processor is not None:
                img_embeddings, txt_embeddings = self._encode_siglip(
                    normalized_keyframes, chunks
                )
            else:
                img_embeddings, txt_embeddings = self._encode_local(
                    normalized_keyframes, chunks
                )
        except MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("SigLIP cross-modal inference failed: %s", exc)
            return CrossModalResult(
                is_out_of_context=False,
                calibrated_similarity=None,
                raw_similarity=None,
                has_panic_keywords=has_panic,
                matched_keywords=matched_keywords,
                status="FAILED",
            )

        pooled_visual = _pool_keyframe_embeddings(img_embeddings)
        normalized_texts = _l2_normalize_rows(
            np.atleast_2d(np.asarray(txt_embeddings, dtype=np.float64))
        )

        chunk_cosines = normalized_texts @ pooled_visual
        raw_sim = float(np.max(chunk_cosines))
        if not math.isfinite(raw_sim):
            raw_sim = 0.0
        raw_sim = max(-1.0, min(1.0, raw_sim))

        calibrated_sim = _calibrate_similarity(raw_sim)
        is_ooc = bool(calibrated_sim < self.ooc_threshold and has_panic)

        return CrossModalResult(
            is_out_of_context=is_ooc,
            calibrated_similarity=calibrated_sim,
            raw_similarity=raw_sim,
            has_panic_keywords=has_panic,
            matched_keywords=matched_keywords,
            status="OK",
        )
