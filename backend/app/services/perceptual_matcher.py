"""
Tier 1 Perceptual Deduplication & Debunk Index Service (Meta PDQ + FAISS Binary Flat).

Computes 256-bit Meta PDQ perceptual hashes packed into 32-byte uint8 vectors and
queries a FAISS IndexBinaryFlat(256) index of certified fact-checked debunks in < 15ms.
"""

import json
import logging
import os
import re
import threading
import warnings
from collections.abc import Iterable
from typing import Any

import faiss
import numpy as np
import pdqhash
from PIL import Image, ImageOps

from backend.app.core.errors import InvalidMediaError
from backend.app.schemas.forensics import DebunkMatchResult, DebunkRecord
from backend.app.services._image_utils import WARNINGS_LOCK, normalize_pil_mode_to_rgb

logger = logging.getLogger(__name__)

PDQ_BITS: int = 256
PDQ_BYTES: int = 32
DEFAULT_HAMMING_THRESHOLD: int = 30
MAX_IMAGE_PIXELS: int = 50_000_000
MAX_IMAGE_DIMENSION: int = 12_000

_PDQ_WARMUP_LOCK = threading.Lock()
_WARNINGS_LOCK = WARNINGS_LOCK
_PDQ_WARMED: bool = False
_CANONICAL_NONNEG_INT_RE = re.compile(r"(?:0|[1-9][0-9]*)")
_CANONICAL_NEG_INT_RE = re.compile(r"-[1-9][0-9]*")

# Prevent FAISS OpenMP from spawning 16 worker threads on small/fast binary flat scans
# (eliminates ~10ms OpenMP barrier spikes and avoids CPU oversubscription with ONNX/Whisper).
try:
    faiss.omp_set_num_threads(1)
except (AttributeError, RuntimeError, OSError) as exc:
    logger.debug("Unable to set FAISS OpenMP thread count to 1: %s", exc)


def _warmup_pdq_once() -> None:
    """Warm pdqhash 512x512 Jarosz path once per process to prevent cold-start >15ms spikes."""
    global _PDQ_WARMED
    if _PDQ_WARMED:
        return
    with _PDQ_WARMUP_LOCK:
        if _PDQ_WARMED:
            return
        try:
            pdqhash.compute(np.zeros((512, 512, 3), dtype=np.uint8))
        except (RuntimeError, ValueError, OSError) as exc:
            logger.debug("PDQ warmup skipped due to error: %s", exc)
        _PDQ_WARMED = True


def _ensure_rgb(image: Image.Image) -> Image.Image:
    """
    Validate PIL Image (dimensions/pixel cap, full decompression, EXIF orientation)
    and normalize any color mode safely to 8-bit RGB.
    """
    if not isinstance(image, Image.Image):
        raise InvalidMediaError(
            message="Invalid image input; expected PIL.Image.Image instance",
            detail=f"Received type: {type(image).__name__}",
        )

    width, height = image.size
    if width <= 0 or height <= 0:
        raise InvalidMediaError(
            message=f"Invalid image dimensions ({width}x{height})",
            detail=f"width={width}, height={height}",
        )
    if max(width, height) > MAX_IMAGE_DIMENSION or (width * height) > MAX_IMAGE_PIXELS:
        raise InvalidMediaError(
            message=(
                f"Image dimensions ({width}x{height}) exceed maximum allowed pixel budget "
                f"({MAX_IMAGE_PIXELS} pixels / {MAX_IMAGE_DIMENSION} px max side)"
            ),
            detail=f"width={width}, height={height}",
        )

    pil_pixel_limit = Image.MAX_IMAGE_PIXELS
    needs_bomb_guard = pil_pixel_limit is not None and (width * height) > pil_pixel_limit
    try:
        if needs_bomb_guard:
            with _WARNINGS_LOCK, warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                image.load()
        else:
            image.load()
    except MemoryError:
        raise
    except Exception as exc:
        raise InvalidMediaError(
            message=f"Corrupt or unreadable image payload: {exc}",
            detail=str(exc),
        ) from exc

    # Normalize EXIF orientation to match Phase 1 preprocessor canonical frame orientation
    try:
        if image.getexif().get(274, 1) != 1:
            transposed = ImageOps.exif_transpose(image)
            if transposed is not None:
                image = transposed
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        logger.debug("EXIF orientation transpose skipped: %s", exc)

    return normalize_pil_mode_to_rgb(image)


def _validate_threshold(threshold: int) -> int:
    """Validate integer Hamming distance threshold in [0, PDQ_BITS] (0..256)."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, np.integer)):
        raise ValueError(f"threshold must be an integer, got {type(threshold).__name__}")
    val = int(threshold)
    if val < 0 or val > PDQ_BITS:
        raise ValueError(f"threshold must be in [0, {PDQ_BITS}], got {val}")
    return val


def _coerce_path(path: str | os.PathLike[str], arg_name: str) -> str:
    """Convert str or PathLike to non-empty str for FAISS/filesystem compatibility."""
    if path is None:
        raise ValueError(f"{arg_name} must be a non-empty path")
    coerced = os.fspath(path)
    if not isinstance(coerced, str) or not coerced.strip():
        raise ValueError(f"{arg_name} must be a non-empty path")
    return coerced


def _strict_json_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Parse JSON object while rejecting duplicate keys."""
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r} in records metadata")
        obj[key] = value
    return obj


def _reject_json_constant(value: str) -> Any:
    """Reject non-standard JSON tokens such as NaN, Infinity, and -Infinity."""
    raise ValueError(f"Invalid non-standard JSON constant {value!r}")


def _resolve_image_path(image_path: str, manifest_path: str) -> str:
    """Resolve an image path relative to the directory containing manifest_path, falling back to CWD."""
    if not image_path:
        raise FileNotFoundError("Empty image_path in manifest item")
    if os.path.isabs(image_path):
        if os.path.isfile(image_path):
            return image_path
        raise FileNotFoundError(f"Debunk image file not found: {image_path}")

    manifest_dir = os.path.dirname(os.path.abspath(manifest_path))
    rel_to_manifest = os.path.join(manifest_dir, image_path)
    if os.path.isfile(rel_to_manifest):
        return rel_to_manifest

    if os.path.isfile(image_path):
        return image_path

    raise FileNotFoundError(f"Debunk image file not found: {image_path}")


def _validate_distinct_paths(abs_filepath: str, abs_meta_path: str) -> None:
    """Reject identical, symlink-equivalent, or hardlink-equivalent index and metadata paths."""
    is_same = (
        abs_filepath == abs_meta_path
        or os.path.realpath(abs_filepath) == os.path.realpath(abs_meta_path)
    )
    if not is_same and os.path.exists(abs_filepath) and os.path.exists(abs_meta_path):
        try:
            is_same = os.path.samefile(abs_filepath, abs_meta_path)
        except OSError:
            is_same = False
    if is_same:
        raise ValueError(
            f"filepath and records_path must refer to distinct files: '{abs_filepath}'"
        )


class PerceptualMatcher:
    """
    Meta PDQ 256-bit perceptual hash matcher backed by FAISS IndexBinaryFlat(256).
    Thread-safe for concurrent FastAPI reads and synchronized index updates.
    """

    def __init__(
        self,
        index_path: str | os.PathLike[str] | None = None,
        records_path: str | os.PathLike[str] | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.index: faiss.IndexBinaryFlat = faiss.IndexBinaryFlat(PDQ_BITS)
        self.records: dict[int, DebunkRecord] = {}

        if index_path is not None:
            self.load_index(index_path, records_path=records_path)
        _warmup_pdq_once()

    @property
    def total_records(self) -> int:
        """Return total number of indexed debunk vectors."""
        with self._lock:
            return int(self.index.ntotal)

    @staticmethod
    def compute_pdq_hash(img: Image.Image) -> np.ndarray:
        """
        Compute 256-bit Meta PDQ hash for a PIL Image packed as (1, 32) uint8 vector.
        Unpacks the (hash_bits, quality) 2-tuple returned by pdqhash.compute().
        """
        rgb_img = _ensure_rgb(img)
        rgb_array = np.asarray(rgb_img, dtype=np.uint8)
        if not rgb_array.flags["C_CONTIGUOUS"]:
            rgb_array = np.ascontiguousarray(rgb_array)
        raw_res = pdqhash.compute(rgb_array)
        hash_bits = (
            raw_res[0]
            if isinstance(raw_res, (tuple, list))
            and len(raw_res) == 2
            and isinstance(raw_res[0], (list, tuple, np.ndarray))
            else raw_res
        )
        bit_array = np.array(hash_bits, dtype=np.uint8).reshape(-1)
        if bit_array.size != PDQ_BITS:
            raise InvalidMediaError(
                message=f"Unexpected PDQ hash length: expected {PDQ_BITS} bits, got {bit_array.size}",
                detail=f"bit_array.shape={bit_array.shape}",
            )
        packed = np.ascontiguousarray(np.packbits(bit_array).reshape(1, PDQ_BYTES), dtype=np.uint8)
        return packed

    def clear(self) -> None:
        """Reset the FAISS binary index and metadata lookup table."""
        with self._lock:
            self.index = faiss.IndexBinaryFlat(PDQ_BITS)
            self.records = {}

    def add_record(self, img: Image.Image, record: DebunkRecord) -> int:
        """Compute PDQ hash for img, add vector to FAISS binary index, and store DebunkRecord."""
        if not isinstance(record, DebunkRecord):
            raise TypeError(f"record must be a DebunkRecord instance, got {type(record).__name__}")
        packed = self.compute_pdq_hash(img)
        with self._lock:
            record_id = int(self.index.ntotal)
            self.index.add(packed)
            self.records[record_id] = record
            return record_id

    def populate_from_manifest(
        self,
        manifest_path: str | os.PathLike[str],
        reset: bool = False,
    ) -> int:
        """
        Read benchmark manifest.json and index all items with type == 'KNOWN_DEBUNK'.
        Returns the number of newly indexed debunk records.
        """
        manifest_str = _coerce_path(manifest_path, "manifest_path")
        if not os.path.isfile(manifest_str):
            raise FileNotFoundError(f"Manifest file not found: {manifest_str}")

        with open(manifest_str, "r", encoding="utf-8") as f:
            manifest_data: Any = json.load(f, parse_constant=_reject_json_constant)

        if not isinstance(manifest_data, list):
            raise ValueError(f"Manifest JSON must be a list of entries, got {type(manifest_data).__name__}")

        staged: list[tuple[np.ndarray, DebunkRecord]] = []
        for item in manifest_data:
            if not isinstance(item, dict):
                continue
            if item.get("type") != "KNOWN_DEBUNK":
                continue

            raw_id = item.get("id")
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise ValueError("KNOWN_DEBUNK manifest entry is missing required non-empty 'id' field")
            raw_image_path = item.get("image_path")
            if not isinstance(raw_image_path, str) or not raw_image_path.strip():
                raise ValueError(f"KNOWN_DEBUNK manifest entry '{raw_id}' is missing non-empty 'image_path'")

            raw_meta = item.get("debunk_metadata")
            if raw_meta is None:
                meta: dict[str, Any] = {}
            elif isinstance(raw_meta, dict):
                meta = raw_meta
            else:
                raise ValueError(
                    f"KNOWN_DEBUNK manifest entry '{raw_id}' has invalid debunk_metadata type: "
                    f"{type(raw_meta).__name__}"
                )

            raw_caption = item.get("caption")
            raw_source = meta.get("factcheck_source")
            raw_url = meta.get("debunk_url")
            raw_verdict = item.get("ground_truth_verdict")
            raw_date = meta.get("original_date")
            record = DebunkRecord(
                debunk_id=raw_id,
                headline="" if raw_caption is None else str(raw_caption),
                factcheck_source="AltNews" if raw_source is None else str(raw_source),
                debunk_url="" if raw_url is None else str(raw_url),
                veracity_status=(
                    "MISLEADING_OUT_OF_CONTEXT" if raw_verdict is None else raw_verdict
                ),
                original_date="" if raw_date is None else str(raw_date),
            )

            resolved_img_path = _resolve_image_path(raw_image_path, manifest_str)
            try:
                with _WARNINGS_LOCK, warnings.catch_warnings():
                    warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                    raw_img = Image.open(resolved_img_path)
                with raw_img:
                    packed = self.compute_pdq_hash(raw_img)
            except InvalidMediaError:
                raise
            except MemoryError:
                raise
            except Exception as exc:
                raise InvalidMediaError(
                    message=f"Corrupt or unreadable manifest image '{resolved_img_path}': {exc}",
                    detail=str(exc),
                ) from exc

            staged.append((packed, record))

        with self._lock:
            if reset:
                self.index = faiss.IndexBinaryFlat(PDQ_BITS)
                self.records = {}

            if staged:
                vectors = np.ascontiguousarray(
                    np.vstack([vec for vec, _ in staged]),
                    dtype=np.uint8,
                )
                start_id = int(self.index.ntotal)
                self.index.add(vectors)
                for offset, (_, record) in enumerate(staged):
                    self.records[start_id + offset] = record

        return len(staged)

    def save_index(
        self,
        filepath: str | os.PathLike[str],
        records_path: str | os.PathLike[str] | None = None,
    ) -> None:
        """Persist FAISS binary index via faiss.write_index_binary and companion JSON metadata atomically."""
        filepath_str = _coerce_path(filepath, "filepath")
        meta_path_str = (
            _coerce_path(records_path, "records_path")
            if records_path is not None
            else f"{filepath_str}.records.json"
        )

        abs_filepath = os.path.abspath(filepath_str)
        abs_meta_path = os.path.abspath(meta_path_str)
        _validate_distinct_paths(abs_filepath, abs_meta_path)
        if os.path.isdir(abs_filepath):
            raise IsADirectoryError(f"Index destination is a directory: {abs_filepath}")
        if os.path.isdir(abs_meta_path):
            raise IsADirectoryError(f"Records metadata destination is a directory: {abs_meta_path}")

        for target in (abs_filepath, abs_meta_path):
            parent = os.path.dirname(target)
            if parent:
                os.makedirs(parent, exist_ok=True)

        suffix = f".tmp.{os.getpid()}.{threading.get_ident()}"
        tmp_idx_path = f"{abs_filepath}{suffix}"
        tmp_meta_path = f"{abs_meta_path}{suffix}"

        with self._lock:
            serialized_records = {
                str(idx): record.model_dump()
                for idx, record in sorted(self.records.items())
            }
            try:
                with open(tmp_meta_path, "w", encoding="utf-8") as f:
                    json.dump(serialized_records, f, indent=2)
                faiss.write_index_binary(self.index, tmp_idx_path)
                os.replace(tmp_meta_path, abs_meta_path)
                os.replace(tmp_idx_path, abs_filepath)
            finally:
                for tmp_file in (tmp_idx_path, tmp_meta_path):
                    if os.path.exists(tmp_file):
                        try:
                            os.unlink(tmp_file)
                        except OSError:
                            pass

    def load_index(
        self,
        filepath: str | os.PathLike[str],
        records_path: str | os.PathLike[str] | None = None,
    ) -> None:
        """Load FAISS binary index via faiss.read_index_binary and companion JSON metadata."""
        filepath_str = _coerce_path(filepath, "filepath")
        if not os.path.isfile(filepath_str):
            raise FileNotFoundError(f"FAISS binary index file not found: {filepath_str}")

        meta_path_str = (
            _coerce_path(records_path, "records_path")
            if records_path is not None
            else f"{filepath_str}.records.json"
        )
        abs_filepath = os.path.abspath(filepath_str)
        abs_meta_path = os.path.abspath(meta_path_str)
        _validate_distinct_paths(abs_filepath, abs_meta_path)
        if records_path is not None and not os.path.isfile(meta_path_str):
            raise FileNotFoundError(f"Records metadata file not found: {meta_path_str}")

        loaded_index = faiss.read_index_binary(filepath_str)
        if not isinstance(loaded_index, faiss.IndexBinaryFlat):
            raise ValueError(
                f"Expected FAISS IndexBinaryFlat, got {type(loaded_index).__name__}"
            )
        if int(loaded_index.d) != PDQ_BITS:
            raise ValueError(
                f"Loaded binary index dimension mismatch: expected {PDQ_BITS}, got {loaded_index.d}"
            )

        ntotal = int(loaded_index.ntotal)
        loaded_records: dict[int, DebunkRecord] = {}

        if os.path.isfile(meta_path_str):
            with open(meta_path_str, "r", encoding="utf-8") as f:
                raw_records = json.load(
                    f,
                    object_pairs_hook=_strict_json_object_pairs,
                    parse_constant=_reject_json_constant,
                )
            if not isinstance(raw_records, dict):
                raise ValueError("Records metadata JSON must be an object mapping IDs to records")
            for key, val in raw_records.items():
                if not isinstance(key, str):
                    raise ValueError(
                        f"Invalid record ID key {key!r} in '{meta_path_str}': "
                        "expected strict non-negative base-10 integer string"
                    )
                if _CANONICAL_NEG_INT_RE.fullmatch(key) is not None:
                    neg_idx = int(key)
                    raise ValueError(
                        f"Record ID {neg_idx} in '{meta_path_str}' is out of bounds "
                        f"for index size {ntotal}"
                    )
                if _CANONICAL_NONNEG_INT_RE.fullmatch(key) is None:
                    raise ValueError(
                        f"Invalid record ID key {key!r} in '{meta_path_str}': "
                        "expected strict non-negative base-10 integer string"
                    )
                idx = int(key)
                if idx < 0 or idx >= ntotal:
                    raise ValueError(
                        f"Record ID {idx} in '{meta_path_str}' is out of bounds for index size {ntotal}"
                    )
                loaded_records[idx] = DebunkRecord.model_validate(val)

            if ntotal > 0 and len(loaded_records) != ntotal:
                logger.warning(
                    "Loaded FAISS binary index has %d vectors while metadata has %d records.",
                    ntotal,
                    len(loaded_records),
                )
        elif ntotal > 0:
            logger.warning(
                "Loaded non-empty binary index (%d vectors) without companion records file '%s'.",
                ntotal,
                meta_path_str,
            )

        with self._lock:
            self.index = loaded_index
            self.records = loaded_records

    def search_image(
        self,
        img: Image.Image,
        threshold: int = DEFAULT_HAMMING_THRESHOLD,
    ) -> DebunkMatchResult:
        """Search a single PIL image against the FAISS binary index within Hamming threshold."""
        max_dist = _validate_threshold(threshold)
        packed = self.compute_pdq_hash(img)

        with self._lock:
            if self.index.ntotal == 0:
                return DebunkMatchResult(matched=False)

            distances, indices = self.index.search(packed, 1)
            dist = int(distances[0][0])
            idx = int(indices[0][0])
            if idx >= 0 and dist <= max_dist:
                return DebunkMatchResult(
                    matched=True,
                    hamming_distance=dist,
                    record=self.records.get(idx),
                    matched_keyframe_index=0,
                )

        return DebunkMatchResult(matched=False)

    def search_keyframes(
        self,
        keyframes: Iterable[Image.Image],
        threshold: int = DEFAULT_HAMMING_THRESHOLD,
    ) -> DebunkMatchResult:
        """
        Search a sequence of visual keyframes against the FAISS binary index.
        Unimodal guard: immediately returns matched=False when keyframes is empty.
        Returns the closest match (minimum Hamming distance <= threshold).
        """
        max_dist = _validate_threshold(threshold)
        if keyframes is None:
            return DebunkMatchResult(matched=False)
        kf_list = list(keyframes) if not isinstance(keyframes, list) else keyframes
        if not kf_list:
            return DebunkMatchResult(matched=False)

        packed_list = [self.compute_pdq_hash(kf) for kf in kf_list]
        query_matrix = np.ascontiguousarray(np.vstack(packed_list), dtype=np.uint8)

        with self._lock:
            if self.index.ntotal == 0:
                return DebunkMatchResult(matched=False)

            distances, indices = self.index.search(query_matrix, 1)
            best_k: int | None = None
            best_dist: int | None = None
            best_idx: int | None = None

            for k in range(len(kf_list)):
                dist = int(distances[k][0])
                idx = int(indices[k][0])
                if idx >= 0 and dist <= max_dist and (best_dist is None or dist < best_dist):
                    best_dist = dist
                    best_idx = idx
                    best_k = k

            if best_k is not None and best_dist is not None and best_idx is not None:
                return DebunkMatchResult(
                    matched=True,
                    hamming_distance=best_dist,
                    record=self.records.get(best_idx),
                    matched_keyframe_index=best_k,
                )

        return DebunkMatchResult(matched=False)
