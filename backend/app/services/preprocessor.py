"""
In-Memory Media Preprocessing & Normalization Engine for WhatsApp Panic Shield.

Processes images, audio voice notes, and video payloads with zero persistent disk I/O
(NFR-03: WhatsApp privacy compliance) by buffering container payloads strictly in tmpfs
(`/dev/shm`, failing fast if unavailable rather than silently degrading to disk).
Decodes, resamples audio to 16 kHz Mono float32 PCM (clipped to [-1.0, 1.0]),
downmixes multichannel audio, and extracts aspect-ratio-preserved RGB keyframes (<= 512 px).
"""

import io
import logging
import math
import os
import re
import struct
import tempfile
import time
import unicodedata
import warnings
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from av.audio.resampler import AudioResampler
from av.audio.stream import AudioStream
from av.video.stream import VideoStream
from PIL import Image, ImageOps

from backend.app.core.errors import (
    AudioExtractionError,
    InvalidMediaError,
    MediaProcessingTimeoutError,
    MediaStorageError,
    PanicShieldError,
    PayloadTooLargeError,
    UnsupportedFormatError,
)
from backend.app.schemas.preprocessor import PreprocessedMedia
from backend.app.services._image_utils import WARNINGS_LOCK, normalize_pil_mode_to_rgb

logger = logging.getLogger(__name__)

# Constants & Container Specifications
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mkv", ".avi", ".mov", ".webm", ".3gp"})
AUDIO_EXTENSIONS: frozenset[str] = frozenset({".ogg", ".opus", ".wav", ".mp3", ".m4a", ".aac", ".flac"})
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tiff", ".tif"})

MAX_KEYFRAME_DIMENSION: int = 512
TARGET_AUDIO_SAMPLE_RATE: int = 16000
MAX_PROCESSING_TIMEOUT_SECONDS: float = 15.0
MAX_UPLOAD_BYTES: int = 100 * 1024 * 1024  # 100 MiB boundary guard
MAX_IMAGE_PIXELS: int = 50_000_000  # 50 MP cap to prevent memory amplification DoS
MAX_IMAGE_DIMENSION: int = 12_000  # Max width or height (px) before pixel decode
MAX_AUDIO_DURATION_SECONDS: float = 300.0  # 5 minutes max decoded audio
MAX_FILENAME_LENGTH: int = 128

AUDIO_DURATION_TOLERANCE_MIN_SECONDS: float = 0.18
AUDIO_DURATION_TOLERANCE_RATIO: float = 0.05
MAX_UNIFORM_KEYFRAME_SLOTS: int = 32
HIGH_RES_FRAME_PIXELS: int = 1280 * 720

# Restrict FFmpeg demuxers & protocols to prevent playlist SSRF / local-file inclusion (e.g. HLS/concat)
ALLOWED_CONTAINER_DEMUXERS: str = "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,ogg,wav,mp3,aac,flac"

# Ensure Pillow rejects decompression bombs with DecompressionBombError instead of a warning
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

_MPEG_V1_L3_BITRATES_KBPS: tuple[int, ...] = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0)
_MPEG_V2_L3_BITRATES_KBPS: tuple[int, ...] = (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0)
_MPEG_V1_RATES: tuple[int, ...] = (44100, 48000, 32000, 0)
_MPEG_V2_RATES: tuple[int, ...] = (22050, 24000, 16000, 0)
_MPEG_V25_RATES: tuple[int, ...] = (11025, 12000, 8000, 0)
_ALLOWED_TEMP_SUFFIXES: frozenset[str] = VIDEO_EXTENSIONS | AUDIO_EXTENSIONS
_IMAGE_CODEC_NAMES: frozenset[str] = frozenset({"mjpeg", "jpeg", "png", "bmp", "webp", "gif", "tiff"})
_ISOBMFF_AVIF_BRANDS: frozenset[bytes] = frozenset({b"avif", b"avis"})
_ISOBMFF_HEIF_BRANDS: frozenset[bytes] = frozenset({b"heic", b"heix", b"hevc", b"hevx"})
_ISOBMFF_IMAGE_BRANDS: frozenset[bytes] = (
    _ISOBMFF_AVIF_BRANDS | _ISOBMFF_HEIF_BRANDS | frozenset({b"mif1", b"msf1", b"miaf"})
)
_ISOBMFF_AUDIO_BRANDS: frozenset[bytes] = frozenset({b"M4A ", b"M4B ", b"M4P "})
_ISOBMFF_LEADING_BOXES: frozenset[bytes] = frozenset(
    {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot", b"styp"}
)
_ISOBMFF_NON_FTYP_BOXES: frozenset[bytes] = _ISOBMFF_LEADING_BOXES - {b"ftyp"}
_SEGMENT_TOP_ELEMENTS: frozenset[int] = frozenset(
    {
        0x1F43B675,  # Cluster
        0x1C53BB6B,  # Cues
        0x1254C367,  # Tags
        0x114D9B74,  # SeekHead
        0x1549A966,  # Info
        0x1654AE6B,  # Tracks
        0x1043A770,  # Chapters
        0x1941A469,  # Attachments
    }
)
_SUPPORTED_IMAGE_FORMATS: frozenset[str] = frozenset(
    {"JPEG", "MPO", "PNG", "WEBP", "BMP", "GIF", "TIFF", "AVIF", "HEIF"}
)


def _resolve_shm_dir() -> str:
    """
    Resolve in-memory tmpfs directory strictly without falling back to disk temp directories.
    Raises RuntimeError if `/dev/shm` (or explicit PANIC_SHIELD_SHM_DIR) is unavailable.
    """
    configured = os.environ.get("PANIC_SHIELD_SHM_DIR", "/dev/shm")
    if not configured or not os.path.isdir(configured):
        raise RuntimeError(
            f"In-memory tmpfs directory '{configured}' is unavailable; "
            "refusing silent fallback to persistent disk storage (NFR-03)."
        )
    return configured


SHM_DIR: str = _resolve_shm_dir()


def _sanitize_filename(filename: str | None) -> str:
    """Normalize client filename: strip paths, control/format characters, dot-segments, and cap length."""
    if not filename:
        return ""
    # Handle both POSIX '/' and Windows '\\' path separators before basename
    base = os.path.basename(filename.replace("\\", "/"))
    # Strip all Unicode control/format chars (C0, C1, NUL, CR/LF, bidi overrides)
    cleaned = "".join(ch for ch in base if unicodedata.category(ch)[0] != "C").strip()
    if cleaned in ("", ".", ".."):
        return ""
    if len(cleaned) <= MAX_FILENAME_LENGTH:
        return cleaned
    stem, ext = os.path.splitext(cleaned)
    if ext and len(ext) <= 16:
        max_stem = MAX_FILENAME_LENGTH - len(ext)
        return f"{stem[:max_stem]}{ext}"
    return cleaned[:MAX_FILENAME_LENGTH]


def _safe_temp_suffix(clean_filename: str) -> str:
    """Return a strictly allow-listed media suffix (never arbitrary playlist extensions like .m3u8)."""
    if not clean_filename:
        return ".tmp"
    suffix = Path(clean_filename).suffix.lower()
    if suffix in _ALLOWED_TEMP_SUFFIXES:
        return suffix
    return ".tmp"


def _sanitize_error_message(error: Exception, temp_path: str, filename: str) -> str:
    """Strip internal tmpfs file paths from error messages to protect privacy (NFR-03)."""
    raw_msg = str(error)
    display_name = filename or "media_payload"
    if temp_path:
        raw_msg = raw_msg.replace(temp_path, display_name)
    shm_roots = {SHM_DIR, "/dev/shm", "/run/shm"}
    try:
        shm_roots.add(os.path.realpath(SHM_DIR))
    except OSError:
        pass
    for shm_root in shm_roots:
        if shm_root:
            raw_msg = re.sub(
                rf"{re.escape(shm_root)}/[^\s'\"\]\),;:]*",
                display_name,
                raw_msg,
            )
            raw_msg = raw_msg.replace(shm_root, "[tmpfs]")
    raw_msg = re.sub(r"<_io\.BytesIO object at 0x[0-9a-fA-F]+>", display_name, raw_msg)
    raw_msg = re.sub(r"\[Errno\s+-?\d+\]\s*", "", raw_msg).strip()
    return raw_msg


def _detect_magic_media_type(head: bytes | bytearray | memoryview) -> str | None:
    """
    Detect media category based on validated magic numbers in leading bytes.
    Returns 'image', 'unsupported_image', 'video', 'audio', or None if unrecognized.
    """
    if not isinstance(head, bytes):
        head = bytes(head)
    if len(head) < 3:
        return None

    # Images
    if head.startswith(b"\xff\xd8\xff"):  # JPEG / MPO
        return "image"
    if len(head) >= 8 and head.startswith(b"\x89PNG\r\n\x1a\n"):  # PNG
        return "image"
    if len(head) >= 6 and head.startswith((b"GIF87a", b"GIF89a")):  # GIF
        return "image"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WEBP":  # WEBP
        return "image"
    if len(head) >= 4 and head.startswith((b"II*\x00", b"MM\x00*")):  # TIFF
        return "image"
    if len(head) >= 14 and head[:2] == b"BM":  # BMP (validate header fields to avoid text false positives)
        bf_size, reserved, bf_off_bits = struct.unpack("<III", head[2:14])
        if reserved == 0 and bf_size >= 26 and 26 <= bf_off_bits <= bf_size:
            return "image"

    # Audio
    if (
        len(head) >= 5
        and head[:3] == b"ID3"
        and head[3] in (2, 3, 4)
        and head[4] == 0
        and (len(head) < 10 or all(b < 0x80 for b in head[6:10]))
    ):
        return "audio"
    if len(head) >= 4 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0:
        version = (head[1] >> 3) & 0x03
        layer = (head[1] >> 1) & 0x03
        if version != 1 and layer != 0:  # MPEG Audio frame (MP1/MP2/MP3)
            bitrate_idx = (head[2] >> 4) & 0x0F
            sample_rate_idx = (head[2] >> 2) & 0x03
            if 0 < bitrate_idx < 15 and sample_rate_idx < 3:
                return "audio"
        elif (head[1] & 0xF6) == 0xF0:  # ADTS AAC frame (12-bit 0xFFF sync + layer == 0)
            sample_rate_idx = (head[2] >> 2) & 0x0F
            if sample_rate_idx < 13:
                if len(head) < 6:
                    return "audio"
                frame_len = ((head[3] & 0x03) << 11) | (head[4] << 3) | (head[5] >> 5)
                if frame_len >= 7:
                    return "audio"
    if len(head) >= 4 and head.startswith(b"OggS"):  # OGG / Opus / Vorbis
        return "audio"
    if len(head) >= 4 and head.startswith(b"fLaC"):  # FLAC
        return "audio"
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"WAVE":  # WAV
        return "audio"

    # ISO-BMFF (MP4 / MOV / 3GP / M4A / AVIF / HEIC)
    if len(head) >= 12 and head[4:8] == b"ftyp":
        box_size = struct.unpack(">I", head[:4])[0]
        brand = head[8:12]
        if 12 <= box_size <= 4096 and all(32 <= b < 127 for b in brand):
            compat_end = min(len(head), box_size)
            compat_brands = [
                head[i : i + 4] for i in range(16, max(16, compat_end - 3), 4)
            ]
            if brand in _ISOBMFF_IMAGE_BRANDS:
                reg_exts = Image.registered_extensions()
                avif_supported = ".avif" in reg_exts or "AVIF" in reg_exts.values()
                heif_supported = (
                    ".heic" in reg_exts or ".heif" in reg_exts or "HEIF" in reg_exts.values()
                )
                all_brands = (brand, *compat_brands)
                if any(b in _ISOBMFF_AVIF_BRANDS for b in all_brands):
                    return "image" if avif_supported else "unsupported_image"
                if any(b in _ISOBMFF_HEIF_BRANDS for b in all_brands):
                    return "image" if heif_supported else "unsupported_image"
                return "unsupported_image"
            if brand in _ISOBMFF_AUDIO_BRANDS:
                return "audio"
            return "video"
    if len(head) >= 8 and head[4:8] in _ISOBMFF_NON_FTYP_BOXES:
        box_size = struct.unpack(">I", head[:4])[0]
        if box_size == 1 or (box_size >= 8 and head[:2] == b"\x00\x00"):
            return "video"

    # Matroska (MKV) / WebM
    if len(head) >= 4 and head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video"

    # AVI
    if len(head) >= 12 and head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "video"

    return None


def _read_ebml_vint(buf: bytes, pos: int, keep_marker: bool = False) -> tuple[int | None, int]:
    """Read an EBML variable-size integer (VINT). Returns (value_or_None_if_unknown, next_pos)."""
    if pos >= len(buf):
        return None, pos
    first = buf[pos]
    if first == 0:
        return None, pos
    length = 1
    mask = 0x80
    while not (first & mask):
        mask >>= 1
        length += 1
        if length > 8:
            return None, pos
    if pos + length > len(buf):
        return None, pos
    val = first if keep_marker else (first & (mask - 1))
    for byte in buf[pos + 1 : pos + length]:
        val = (val << 8) | byte
    if not keep_marker and val == (1 << (7 * length)) - 1:
        return None, pos + length
    return val, pos + length


def _validate_container_integrity(file_bytes: bytes | bytearray | memoryview, clean_filename: str) -> None:
    """
    Verify container-level structural completeness to catch truncated WAV, AVI, Ogg/Opus,
    MP3, ADTS AAC, ISO-BMFF (MP4/MOV/M4A/3GP), and MKV/WebM (including streaming unknown-size
    Segments) that FFmpeg/PyAV might otherwise decode silently in part.
    """
    if not isinstance(file_bytes, bytes):
        file_bytes = bytes(file_bytes)
    n = len(file_bytes)
    display_name = clean_filename or "media_payload"

    # 1. RIFF (WAV / AVI) size & subchunk bounds check
    if n >= 12 and file_bytes[:4] == b"RIFF" and file_bytes[8:12] in (b"WAVE", b"AVI "):
        form_label = "WAV" if file_bytes[8:12] == b"WAVE" else "AVI"
        riff_size = struct.unpack("<I", file_bytes[4:8])[0]
        if riff_size != 0xFFFFFFFF and 0 < riff_size < 4:
            raise InvalidMediaError(
                message=f"Corrupt {form_label} RIFF size in '{display_name}'",
                detail=f"Invalid RIFF chunk size {riff_size}",
            )
        if riff_size != 0xFFFFFFFF and riff_size > 0 and n < riff_size + 8:
            raise InvalidMediaError(
                message=f"Truncated RIFF container '{display_name}': expected {riff_size + 8} bytes, got {n}",
                detail="RIFF header declares more bytes than present in payload",
            )
        offset = 12
        while offset < n:
            if offset + 8 > n:
                sub_id_prefix = file_bytes[offset : min(n, offset + 4)]
                if all(32 <= b < 127 for b in sub_id_prefix):
                    raise InvalidMediaError(
                        message=f"Truncated {form_label} subchunk header in '{display_name}'",
                        detail=f"Incomplete {form_label} subchunk header at byte offset {offset}",
                    )
                break
            sub_id = file_bytes[offset : offset + 4]
            if not all(32 <= b < 127 for b in sub_id):
                break
            sub_size = struct.unpack("<I", file_bytes[offset + 4 : offset + 8])[0]
            if sub_size != 0xFFFFFFFF and offset + 8 + sub_size > n:
                raise InvalidMediaError(
                    message=f"Truncated {form_label} subchunk in '{display_name}'",
                    detail=f"Subchunk declared {sub_size} bytes past EOF",
                )
            offset += 8 + sub_size + (sub_size & 1)
        return

    # 2. ISO-BMFF (MP4 / MOV / 3GP / M4A) top-level box bounds check
    if n >= 8 and file_bytes[4:8] in _ISOBMFF_LEADING_BOXES:
        pos = 0
        while pos < n:
            if pos + 8 > n:
                if any(b != 0 for b in file_bytes[pos:]):
                    raise InvalidMediaError(
                        message=f"Truncated ISO-BMFF box header in '{display_name}'",
                        detail=f"Incomplete box header at byte offset {pos}",
                    )
                break
            box_size = struct.unpack(">I", file_bytes[pos : pos + 4])[0]
            box_type = file_bytes[pos + 4 : pos + 8]
            if box_size == 0:
                break
            if box_size == 1:
                if pos + 16 > n:
                    raise InvalidMediaError(
                        message=f"Truncated extended ISO-BMFF box header in '{display_name}'",
                        detail=f"Incomplete 64-bit box header at byte offset {pos}",
                    )
                box_size = struct.unpack(">Q", file_bytes[pos + 8 : pos + 16])[0]
                hdr_len = 16
            else:
                hdr_len = 8
            if box_size < hdr_len:
                raise InvalidMediaError(
                    message=f"Corrupt ISO-BMFF box size in '{display_name}'",
                    detail=f"Invalid box size {box_size} at offset {pos}",
                )
            if pos + box_size > n:
                box_name = box_type.decode("latin1", errors="replace")
                raise InvalidMediaError(
                    message=f"Truncated ISO-BMFF '{box_name}' box in '{display_name}'",
                    detail=f"Box at offset {pos} declares {box_size} bytes, only {n - pos} available",
                )
            pos += box_size
        return

    # 3. Ogg (Opus / Vorbis) page framing and End-Of-Stream (EOS) check
    if n >= 4 and file_bytes.startswith(b"OggS"):
        idx = 0
        pages = 0
        last_header_type = 0
        while idx < n:
            if idx + 27 > n or file_bytes[idx : idx + 4] != b"OggS":
                raise InvalidMediaError(
                    message=f"Truncated or corrupt Ogg page in '{display_name}'",
                    detail=f"Invalid or incomplete OggS page at byte offset {idx}",
                )
            last_header_type = file_bytes[idx + 5]
            nseg = file_bytes[idx + 26]
            seg_start = idx + 27
            body_start = seg_start + nseg
            if body_start > n:
                raise InvalidMediaError(
                    message=f"Truncated Ogg segment table in '{display_name}'",
                    detail=f"Incomplete Ogg segment table at byte offset {idx}",
                )
            body_len = sum(file_bytes[seg_start:body_start])
            if body_start + body_len > n:
                raise InvalidMediaError(
                    message=f"Truncated Ogg page body in '{display_name}'",
                    detail=f"Incomplete Ogg page payload at byte offset {idx}",
                )
            pages += 1
            idx = body_start + body_len
        if pages == 0 or (last_header_type & 0x04) == 0:
            raise InvalidMediaError(
                message=f"Truncated Ogg stream in '{display_name}' (missing end-of-stream flag)",
                detail="Final Ogg page lacks EOS flag (0x04)",
            )
        return

    # 4. MKV / WebM (EBML) Segment & Cluster bounds check (handles unknown-size live Segments)
    if n >= 4 and file_bytes.startswith(b"\x1a\x45\xdf\xa3"):
        eid, pos = _read_ebml_vint(file_bytes, 0, keep_marker=True)
        if eid == 0x1A45DFA3:
            esz, pos = _read_ebml_vint(file_bytes, pos)
            if esz is None:
                raise InvalidMediaError(
                    message=f"Truncated or corrupt EBML header size in '{display_name}'",
                    detail="EBML header has incomplete or unknown size",
                )
            pos += esz
            if pos >= n:
                raise InvalidMediaError(
                    message=f"Truncated Matroska/WebM container '{display_name}'",
                    detail="Payload ends immediately after EBML header",
                )
            seg_id, pos = _read_ebml_vint(file_bytes, pos, keep_marker=True)
            if seg_id is None:
                raise InvalidMediaError(
                    message=f"Truncated Matroska/WebM segment header in '{display_name}'",
                    detail="Incomplete Segment element ID after EBML header",
                )
            if seg_id == 0x18538067:
                seg_size, seg_start = _read_ebml_vint(file_bytes, pos)
                if seg_start == pos:
                    raise InvalidMediaError(
                        message=f"Truncated Matroska/WebM segment size in '{display_name}'",
                        detail="Incomplete Segment size VINT",
                    )
                if seg_size is not None and seg_start + seg_size > n:
                    raise InvalidMediaError(
                        message=f"Truncated Matroska/WebM container '{display_name}'",
                        detail=f"Segment declares {seg_start + seg_size} bytes, got {n}",
                    )
                seg_end = (seg_start + seg_size) if seg_size is not None else n
                cpos = seg_start
                while cpos < seg_end:
                    cid, c_hdr = _read_ebml_vint(file_bytes, cpos, keep_marker=True)
                    if cid is None:
                        raise InvalidMediaError(
                            message=f"Truncated Matroska/WebM element ID in '{display_name}'",
                            detail=f"Incomplete EBML element ID at offset {cpos}",
                        )
                    csz, c_pay = _read_ebml_vint(file_bytes, c_hdr)
                    if c_pay == c_hdr:
                        raise InvalidMediaError(
                            message=f"Truncated Matroska/WebM element size in '{display_name}'",
                            detail=f"Incomplete EBML element size at offset {c_hdr}",
                        )
                    if csz is not None:
                        if c_pay + csz > seg_end:
                            raise InvalidMediaError(
                                message=f"Truncated Matroska/WebM element in '{display_name}'",
                                detail=f"Element {hex(cid)} at {cpos} declares {csz} bytes past EOF",
                            )
                        cpos = c_pay + csz
                    elif cid == 0x1F43B675:
                        # Unknown-size Cluster: walk sub-elements (Timestamp / SimpleBlock / BlockGroup)
                        spos = c_pay
                        while spos < seg_end:
                            scid, s_hdr = _read_ebml_vint(file_bytes, spos, keep_marker=True)
                            if scid is None:
                                raise InvalidMediaError(
                                    message=f"Truncated Matroska/WebM block in '{display_name}'",
                                    detail=f"Incomplete Cluster child ID at offset {spos}",
                                )
                            if scid in _SEGMENT_TOP_ELEMENTS:
                                break
                            scsz, s_pay = _read_ebml_vint(file_bytes, s_hdr)
                            if s_pay == s_hdr:
                                raise InvalidMediaError(
                                    message=f"Truncated Matroska/WebM block size in '{display_name}'",
                                    detail=f"Incomplete Cluster child size at offset {s_hdr}",
                                )
                            if scsz is None or s_pay + scsz > seg_end:
                                raise InvalidMediaError(
                                    message=f"Truncated Matroska/WebM block payload in '{display_name}'",
                                    detail=f"Cluster block {hex(scid)} truncated at offset {spos}",
                                )
                            spos = s_pay + scsz
                        cpos = spos
                    else:
                        raise InvalidMediaError(
                            message=f"Corrupt Matroska/WebM element size in '{display_name}'",
                            detail=f"Non-Cluster element {hex(cid)} at offset {cpos} has unknown size",
                        )
        return

    # 5. MP3 / ADTS AAC (ID3v2 + NUL padding + MPEG/ADTS frames) mid-frame truncation check
    pos = 0
    saw_id3 = False
    while (
        pos + 10 <= n
        and file_bytes[pos : pos + 3] == b"ID3"
        and file_bytes[pos + 3] in (2, 3, 4)
        and file_bytes[pos + 4] == 0
    ):
        if not all(b < 0x80 for b in file_bytes[pos + 6 : pos + 10]):
            break
        saw_id3 = True
        flags = file_bytes[pos + 5]
        id3_size = (
            (file_bytes[pos + 6] << 21)
            | (file_bytes[pos + 7] << 14)
            | (file_bytes[pos + 8] << 7)
            | file_bytes[pos + 9]
        )
        footer_len = 10 if (file_bytes[pos + 3] == 4 and (flags & 0x10)) else 0
        pos += 10 + id3_size + footer_len
        if pos >= n:
            raise InvalidMediaError(
                message=f"Truncated MP3 container '{display_name}'",
                detail="Payload truncated inside or right after ID3v2 header",
            )

    if saw_id3:
        while pos < n and file_bytes[pos] == 0:
            pos += 1

    if pos + 4 <= n and file_bytes[pos] == 0xFF and (file_bytes[pos + 1] & 0xE0) == 0xE0:
        ver = (file_bytes[pos + 1] >> 3) & 0x03
        lay = (file_bytes[pos + 1] >> 1) & 0x03
        if ver != 1 and lay == 1:
            frames_walked = 0
            while pos + 4 <= n:
                if file_bytes[pos] == 0xFF and (file_bytes[pos + 1] & 0xE0) == 0xE0:
                    f_ver = (file_bytes[pos + 1] >> 3) & 0x03
                    f_lay = (file_bytes[pos + 1] >> 1) & 0x03
                    bri = (file_bytes[pos + 2] >> 4) & 0x0F
                    sri = (file_bytes[pos + 2] >> 2) & 0x03
                    pad = (file_bytes[pos + 2] >> 1) & 0x01
                    if f_ver != 1 and f_lay == 1 and 0 < bri < 15 and sri < 3:
                        br_kbps = _MPEG_V1_L3_BITRATES_KBPS[bri] if f_ver == 3 else _MPEG_V2_L3_BITRATES_KBPS[bri]
                        sr = (
                            _MPEG_V1_RATES[sri]
                            if f_ver == 3
                            else (_MPEG_V2_RATES[sri] if f_ver == 2 else _MPEG_V25_RATES[sri])
                        )
                        flen = ((144 if f_ver == 3 else 72) * br_kbps * 1000) // sr + pad
                        if pos + flen > n:
                            raise InvalidMediaError(
                                message=f"Truncated MP3 audio frame in '{display_name}'",
                                detail=f"Frame at offset {pos} requires {flen} bytes, only {n - pos} available",
                            )
                        frames_walked += 1
                        pos += flen
                        continue
                break
            # If trailing bytes begin an incomplete MPEG header (1..3 bytes) after valid frames
            if (
                frames_walked > 0
                and 0 < (n - pos) < 4
                and file_bytes[pos] == 0xFF
                and (n - pos == 1 or (file_bytes[pos + 1] & 0xE0) == 0xE0)
            ):
                raise InvalidMediaError(
                    message=f"Truncated trailing MP3 frame header in '{display_name}'",
                    detail=f"Incomplete trailing MPEG sync header at offset {pos}",
                )
        elif (file_bytes[pos + 1] & 0xF6) == 0xF0:
            frames_walked = 0
            while pos + 7 <= n:
                if file_bytes[pos] == 0xFF and (file_bytes[pos + 1] & 0xF6) == 0xF0:
                    sri = (file_bytes[pos + 2] >> 2) & 0x0F
                    flen = (
                        ((file_bytes[pos + 3] & 0x03) << 11)
                        | (file_bytes[pos + 4] << 3)
                        | (file_bytes[pos + 5] >> 5)
                    )
                    if sri < 13 and flen >= 7:
                        if pos + flen > n:
                            raise InvalidMediaError(
                                message=f"Truncated ADTS AAC audio frame in '{display_name}'",
                                detail=f"Frame at offset {pos} requires {flen} bytes, only {n - pos} available",
                            )
                        frames_walked += 1
                        pos += flen
                        continue
                break
            if (
                frames_walked > 0
                and 0 < (n - pos) < 7
                and file_bytes[pos] == 0xFF
                and (n - pos == 1 or (file_bytes[pos + 1] & 0xF6) == 0xF0)
            ):
                raise InvalidMediaError(
                    message=f"Truncated trailing ADTS AAC frame header in '{display_name}'",
                    detail=f"Incomplete trailing ADTS header at offset {pos}",
                )


def _jpeg_has_eoi(data: bytes) -> bool:
    """
    Parse JPEG markers skipping metadata segments (e.g. EXIF thumbnails) and verify the
    main image entropy stream terminates with a genuine EOI (0xFFD9) marker.
    """
    n = len(data)
    if n < 4 or not data.startswith(b"\xff\xd8"):
        return False
    idx = 2
    while idx < n:
        while idx < n and data[idx] != 0xFF:
            idx += 1
        while idx < n and data[idx] == 0xFF:
            idx += 1
        if idx >= n:
            return False
        marker = data[idx]
        idx += 1
        if marker == 0xD9:
            return True
        if marker == 0x00 or marker == 0x01 or (0xD0 <= marker <= 0xD7):
            continue
        if idx + 2 > n:
            return False
        seg_len = struct.unpack(">H", data[idx : idx + 2])[0]
        if seg_len < 2 or idx + seg_len > n:
            return False
        idx += seg_len
        if marker == 0xDA:  # Start of Scan (SOS) -> scan entropy-coded stream for next real marker
            while idx < n:
                ff_pos = data.find(b"\xff", idx)
                if ff_pos == -1 or ff_pos + 1 >= n:
                    return False
                next_byte = data[ff_pos + 1]
                if next_byte == 0x00 or (0xD0 <= next_byte <= 0xD7):
                    idx = ff_pos + 2
                elif next_byte == 0xFF:
                    idx = ff_pos + 1
                elif next_byte == 0xD9:
                    return True
                else:
                    idx = ff_pos
                    break
    return False


def _png_has_iend(data: bytes) -> bool:
    """Walk PNG chunks from offset 8 to verify a complete terminal IEND chunk."""
    n = len(data)
    if n < 20 or not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return False
    pos = 8
    while pos + 12 <= n:
        chunk_len = struct.unpack(">I", data[pos : pos + 4])[0]
        chunk_type = data[pos + 4 : pos + 8]
        chunk_end = pos + 12 + chunk_len
        if chunk_end > n:
            return False
        if chunk_type == b"IEND" and chunk_len == 0:
            return True
        pos = chunk_end
    return False


def _gif_has_trailer(data: bytes) -> bool:
    """Walk GIF logical screen, color tables, and image/extension sub-blocks to verify 0x3B trailer."""
    n = len(data)
    if n < 14 or not data.startswith((b"GIF87a", b"GIF89a")):
        return False
    packed = data[10]
    pos = 13
    if packed & 0x80:
        gct_size = 3 * (1 << ((packed & 0x07) + 1))
        pos += gct_size
    while pos < n:
        introducer = data[pos]
        pos += 1
        if introducer == 0x3B:
            return True
        if introducer == 0x21:  # Extension block
            if pos >= n:
                return False
            pos += 1  # extension label
            while True:
                if pos >= n:
                    return False
                sub_len = data[pos]
                pos += 1
                if sub_len == 0:
                    break
                pos += sub_len
                if pos > n:
                    return False
        elif introducer == 0x2C:  # Image Descriptor
            if pos + 9 > n:
                return False
            img_packed = data[pos + 8]
            pos += 9
            if img_packed & 0x80:
                lct_size = 3 * (1 << ((img_packed & 0x07) + 1))
                pos += lct_size
            if pos >= n:
                return False
            pos += 1  # LZW minimum code size
            while True:
                if pos >= n:
                    return False
                sub_len = data[pos]
                pos += 1
                if sub_len == 0:
                    break
                pos += sub_len
                if pos > n:
                    return False
        else:
            return False
    return False


def _ensure_rgb(image: Image.Image) -> Image.Image:
    """Convert any PIL Image mode cleanly into 8-bit RGB without warnings or 16/32-bit clipping."""
    return normalize_pil_mode_to_rgb(image)


def _resize_image_preserve_aspect(image: Image.Image, max_dim: int = MAX_KEYFRAME_DIMENSION) -> Image.Image:
    """
    Resize a PIL Image so that its maximum dimension does not exceed max_dim (px),
    strictly preserving aspect ratio and ensuring RGB mode.
    """
    image = _ensure_rgb(image)
    width, height = image.size
    if width <= 0 or height <= 0:
        raise InvalidMediaError(f"Invalid image dimensions: {width}x{height}")
    if max(width, height) > max_dim:
        scale = float(max_dim) / float(max(width, height))
        new_width = min(max_dim, max(1, round(width * scale)))
        new_height = min(max_dim, max(1, round(height * scale)))
        return image.resize((new_width, new_height), Image.Resampling.LANCZOS)
    return image


def _process_static_image(
    file_bytes: bytes | bytearray | memoryview,
    clean_filename: str,
    client_language: str | None = "auto",
    *,
    raise_unidentified: bool = False,
) -> PreprocessedMedia:
    """
    Process static image upload with pre-decode pixel/dimension checks, immediate decompression
    to guard against truncated payloads, and EXIF orientation normalization.
    Guarantees RGB keyframe <= 512px preserving aspect ratio.
    """
    if not isinstance(file_bytes, bytes):
        file_bytes = bytes(file_bytes)
    try:
        try:
            with WARNINGS_LOCK, warnings.catch_warnings():
                warnings.simplefilter("ignore", Image.DecompressionBombWarning)
                raw_cm = Image.open(io.BytesIO(file_bytes))
        except (PanicShieldError, MemoryError):
            raise
        except Image.DecompressionBombError as exc:
            clean_exc = _sanitize_error_message(exc, "", clean_filename)
            raise InvalidMediaError(
                message=f"Invalid or corrupt media payload: {clean_exc}",
                detail=clean_exc,
            ) from exc
        except Exception as exc:
            clean_exc = _sanitize_error_message(exc, "", clean_filename)
            if raise_unidentified:
                raise Image.UnidentifiedImageError(clean_exc) from exc
            raise InvalidMediaError(
                message=f"Invalid or corrupt media payload: {clean_exc}",
                detail=clean_exc,
            ) from exc

        with raw_cm as raw_img:
            img_format = (raw_img.format or "").upper()
            if img_format not in _SUPPORTED_IMAGE_FORMATS:
                if raise_unidentified:
                    raise Image.UnidentifiedImageError(
                        f"Unsupported image format: {raw_img.format}"
                    )
                raise UnsupportedFormatError(
                    message=f"Unsupported media format '{raw_img.format}' for file: {clean_filename}",
                    detail=f"Image format '{raw_img.format}' is not in supported formats",
                )

            width, height = raw_img.size
            if width <= 0 or height <= 0:
                if raise_unidentified:
                    raise Image.UnidentifiedImageError(f"Invalid image dimensions ({width}x{height})")
                raise InvalidMediaError(f"Image has invalid dimensions ({width}x{height})")
            if max(width, height) > MAX_IMAGE_DIMENSION or (width * height) > MAX_IMAGE_PIXELS:
                raise InvalidMediaError(
                    message=(
                        f"Image dimensions ({width}x{height}) exceed maximum allowed pixel budget "
                        f"({MAX_IMAGE_PIXELS} pixels / {MAX_IMAGE_DIMENSION} px max side)"
                    ),
                    detail=f"width={width}, height={height}, pixels={width * height}",
                )

            # Force full pixel decompression immediately to catch truncated image payloads
            raw_img.load()
            if img_format in ("JPEG", "MPO") and not _jpeg_has_eoi(file_bytes):
                raise InvalidMediaError(
                    message="Invalid or corrupt media payload: truncated JPEG EOI marker",
                    detail="JPEG payload is missing terminal EOI (0xFFD9) marker",
                )
            if img_format == "PNG" and not _png_has_iend(file_bytes):
                raise InvalidMediaError(
                    message="Invalid or corrupt media payload: truncated PNG IEND chunk",
                    detail="PNG payload is missing terminal IEND chunk",
                )
            if img_format == "GIF" and not _gif_has_trailer(file_bytes):
                raise InvalidMediaError(
                    message="Invalid or corrupt media payload: truncated GIF trailer",
                    detail="GIF payload is missing terminal trailer (0x3B)",
                )

            # Apply EXIF orientation tag (e.g. smartphone portrait photos with Orientation=6)
            ImageOps.exif_transpose(raw_img, in_place=True)

            rgb_image = _ensure_rgb(raw_img)
            processed_keyframe = _resize_image_preserve_aspect(rgb_image, max_dim=MAX_KEYFRAME_DIMENSION)
            # Detach keyframe from the `with Image.open(...)` buffer if no copy was made
            if processed_keyframe is raw_img:
                processed_keyframe = processed_keyframe.copy()
    except (PanicShieldError, MemoryError):
        raise
    except Image.UnidentifiedImageError as exc:
        clean_exc = _sanitize_error_message(exc, "", clean_filename)
        if raise_unidentified:
            raise
        raise InvalidMediaError(
            message=f"Invalid or corrupt media payload: {clean_exc}",
            detail=clean_exc,
        ) from exc
    except (Image.DecompressionBombError, OSError, SyntaxError, ValueError, EOFError, ArithmeticError) as exc:
        clean_exc = _sanitize_error_message(exc, "", clean_filename)
        if raise_unidentified and not isinstance(exc, Image.DecompressionBombError):
            raise Image.UnidentifiedImageError(clean_exc) from exc
        raise InvalidMediaError(
            message=f"Invalid or corrupt media payload: {clean_exc}",
            detail=clean_exc,
        ) from exc
    except Exception as exc:
        clean_exc = _sanitize_error_message(exc, "", clean_filename)
        if raise_unidentified:
            raise Image.UnidentifiedImageError(clean_exc) from exc
        raise InvalidMediaError(
            message=f"Invalid or corrupt media payload: {clean_exc}",
            detail=clean_exc,
        ) from exc

    return PreprocessedMedia(
        media_type="image",
        has_audio=False,
        has_visual=True,
        duration_seconds=0.0,
        audio_pcm_bytes=None,
        audio_samples_16k=None,
        keyframes=[processed_keyframe],
        client_language=client_language,
        original_filename=clean_filename,
        file_size_bytes=len(file_bytes),
    )


def _apply_video_display_transform(img: Image.Image, frame: av.VideoFrame) -> Image.Image:
    """Apply container DISPLAYMATRIX rotation/flip metadata to decoded video frames."""
    for sd in getattr(frame, "side_data", ()):
        if getattr(getattr(sd, "type", None), "name", "") != "DISPLAYMATRIX":
            continue
        raw = bytes(sd)
        if len(raw) < 36:
            continue
        m = struct.unpack("<9i", raw[:36])
        a, b = m[0] / 65536.0, m[1] / 65536.0
        c, d = m[3] / 65536.0, m[4] / 65536.0
        s0 = math.hypot(a, c)
        s1 = math.hypot(b, d)
        if s0 <= 1e-6 or s1 <= 1e-6:
            break
        a_n, c_n = a / s0, c / s0
        b_n, d_n = b / s1, d / s1
        det = a_n * d_n - b_n * c_n
        if det < 0.0:
            # Factor out an initial horizontal flip (A = R_theta * F_x => R_theta = A * F_x)
            a_r, b_r = -a_n, -b_n
        else:
            a_r, b_r = a_n, b_n
        rot_ccw = (-math.degrees(math.atan2(b_r, a_r))) % 360.0
        quarter_turns = round(rot_ccw / 90.0) % 4

        if det < 0.0:
            transpose_map = (
                Image.Transpose.FLIP_LEFT_RIGHT,
                Image.Transpose.TRANSPOSE,
                Image.Transpose.FLIP_TOP_BOTTOM,
                Image.Transpose.TRANSVERSE,
            )
            return img.transpose(transpose_map[quarter_turns])

        if quarter_turns == 1:
            return img.transpose(Image.Transpose.ROTATE_90)
        if quarter_turns == 2:
            return img.transpose(Image.Transpose.ROTATE_180)
        if quarter_turns == 3:
            return img.transpose(Image.Transpose.ROTATE_270)
        break
    return img


def _frame_to_keyframe(sample: av.VideoFrame | Image.Image, max_dim: int) -> Image.Image:
    """Convert a cached VideoFrame or pre-resized PIL Image into an upright RGB keyframe <= max_dim."""
    if isinstance(sample, Image.Image):
        img = sample
    else:
        img = _apply_video_display_transform(sample.to_image(), sample)
    return _resize_image_preserve_aspect(img, max_dim=max_dim)


def _is_attached_pic_stream(
    stream: VideoStream,
    has_audio_stream: bool,
    ext: str,
) -> bool:
    """Detect embedded cover-art streams (e.g. MJPEG/PNG covr atoms in M4A/MP4/MP3/FLAC)."""
    disp = getattr(stream, "disposition", None)
    if disp is not None:
        disp_enum = getattr(getattr(av, "stream", None), "Disposition", None)
        attached_flag = getattr(disp_enum, "attached_pic", None)
        if attached_flag is not None and bool(disp & attached_flag):
            return True

    if not has_audio_stream:
        return False

    codec_name = (getattr(stream.codec_context, "name", "") or "").lower()
    if codec_name not in _IMAGE_CODEC_NAMES:
        return False
    frames = int(getattr(stream, "frames", 0) or 0)
    if frames > 1:
        return False
    avg_rate = getattr(stream, "average_rate", None)
    base_rate = getattr(stream, "base_rate", None)
    if avg_rate is None or avg_rate == 90000 or base_rate == 90000:
        return True
    return ext in AUDIO_EXTENSIONS


def _extract_video_keyframes(
    container: av.container.InputContainer,
    video_stream: VideoStream,
    duration_seconds: float | None,
    temp_path: str,
    max_dim: int = MAX_KEYFRAME_DIMENSION,
    timeout_seconds: float = MAX_PROCESSING_TIMEOUT_SECONDS,
) -> tuple[list[Image.Image], float]:
    """
    Sample exactly 3 representative keyframes at 10%, 50%, and 90% of the video duration
    in a single decode pass (never decoding the stream twice).
    If timestamp targets collapse (or duration metadata is inaccurate/absent), selects 3 distinct
    uniformly spaced frames from a bounded single-pass reservoir (<= 32 slots).
    If the video has fewer than 3 frames total, duplicates the final frame so exactly 3 are returned.
    """
    del temp_path  # Retained in signature for caller compatibility; single-pass never reopens.
    start_time = time.perf_counter()

    # Validate container header dimensions when available before allocating decoded frames
    cc_w = int(getattr(video_stream.codec_context, "width", 0) or 0)
    cc_h = int(getattr(video_stream.codec_context, "height", 0) or 0)
    if cc_w > 0 and cc_h > 0 and (max(cc_w, cc_h) > MAX_IMAGE_DIMENSION or (cc_w * cc_h) > MAX_IMAGE_PIXELS):
        raise InvalidMediaError(
            message=f"Video frame dimensions ({cc_w}x{cc_h}) exceed maximum allowed pixel budget",
            detail=f"width={cc_w}, height={cc_h}",
        )

    # Guard codec decoder against malformed bitstreams exceeding pixel cap before frame allocation
    try:
        if not getattr(video_stream.codec_context, "is_open", False):
            video_stream.codec_context.options["max_pixels"] = str(MAX_IMAGE_PIXELS)
    except (AttributeError, TypeError, ValueError, OSError) as exc:
        logger.debug("Unable to set codec max_pixels option: %s", exc)

    targets: list[float] | None = None
    if duration_seconds is not None and duration_seconds > 0.0:
        targets = [
            0.10 * duration_seconds,
            0.50 * duration_seconds,
            0.90 * duration_seconds,
        ]

    best_diffs: list[float] = [float("inf"), float("inf"), float("inf")]
    best_frames: list[av.VideoFrame | Image.Image | None] = [None, None, None]

    # Single-pass bounded uniform sampling reservoir (guarantees O(1) memory and 1x decode)
    uniform_samples: dict[int, av.VideoFrame | Image.Image] = {}
    uniform_step: int = 1
    last_idx: int = -1
    last_sample: av.VideoFrame | Image.Image | None = None

    rate = float(video_stream.average_rate or video_stream.base_rate or 25.0)
    if rate <= 0.0:
        rate = 25.0

    stream_start_pts: float | None = None
    video_start_time = getattr(video_stream, "start_time", None)
    if video_start_time is not None and video_stream.time_base is not None:
        stream_start_pts = float(video_start_time * video_stream.time_base)

    frame_count: int = 0
    min_pts_time: float | None = None
    last_pts_time: float = 0.0
    last_frame_dur: float = 1.0 / rate

    try:
        for frame in container.decode(video_stream):
            if time.perf_counter() - start_time > timeout_seconds:
                raise MediaProcessingTimeoutError("Media decoding timed out during video frame extraction")

            fw = int(frame.width)
            fh = int(frame.height)
            if fw <= 0 or fh <= 0 or max(fw, fh) > MAX_IMAGE_DIMENSION or (fw * fh) > MAX_IMAGE_PIXELS:
                raise InvalidMediaError(
                    message=f"Video frame dimensions ({fw}x{fh}) exceed maximum allowed pixel budget",
                    detail=f"width={fw}, height={fh}",
                )

            idx = frame_count
            frame_count += 1

            # Determine presentation timestamp & frame duration in seconds
            if frame.time is not None:
                pts_time = float(frame.time)
            elif frame.pts is not None and video_stream.time_base is not None:
                pts_time = float(frame.pts * video_stream.time_base)
            else:
                pts_time = float(idx) / rate

            if min_pts_time is None or pts_time < min_pts_time:
                min_pts_time = pts_time
            if stream_start_pts is None:
                stream_start_pts = pts_time
            if pts_time >= last_pts_time or idx == 0:
                last_pts_time = pts_time
                frame_dur = getattr(frame, "duration", None)
                if (
                    isinstance(frame_dur, (int, float))
                    and frame_dur > 0
                    and video_stream.time_base is not None
                ):
                    last_frame_dur = float(frame_dur * video_stream.time_base)
                else:
                    last_frame_dur = 1.0 / rate

            # Pre-resize high-res frames (>720p) before caching to bound RAM strictly
            cached_sample: av.VideoFrame | Image.Image
            if fw * fh > HIGH_RES_FRAME_PIXELS:
                cached_sample = _frame_to_keyframe(frame, max_dim=max_dim)
            else:
                cached_sample = frame

            last_idx = idx
            last_sample = cached_sample

            if targets is not None:
                rel_pts = max(0.0, pts_time - stream_start_pts)
                for i, target in enumerate(targets):
                    diff = abs(rel_pts - target)
                    if diff < best_diffs[i]:
                        best_diffs[i] = diff
                        best_frames[i] = cached_sample

            if idx % uniform_step == 0:
                if len(uniform_samples) >= MAX_UNIFORM_KEYFRAME_SLOTS:
                    uniform_step *= 2
                    uniform_samples = {
                        k: v for k, v in uniform_samples.items() if k % uniform_step == 0
                    }
                if idx % uniform_step == 0:
                    uniform_samples[idx] = cached_sample
    except (PanicShieldError, MemoryError):
        raise
    except (av.error.InvalidDataError, av.error.FFmpegError, ValueError) as exc:
        raise InvalidMediaError(
            message=f"Video stream is corrupt or truncated: {exc}",
            detail=str(exc),
        ) from exc

    if frame_count == 0 or last_sample is None:
        raise InvalidMediaError("Video stream contains no decodable visual frames")

    # Observed duration includes the final frame's display duration
    base_pts = min_pts_time if min_pts_time is not None else 0.0
    if frame_count > 1 and last_pts_time <= base_pts:
        observed_duration = float(frame_count) / rate
    else:
        observed_duration = max(0.0, (last_pts_time - base_pts) + last_frame_dur)

    # Fewer than 3 frames: duplicate final frame to yield exactly 3 keyframes
    if frame_count == 1:
        kf0 = _frame_to_keyframe(uniform_samples[0], max_dim=max_dim)
        return [kf0, kf0.copy(), kf0.copy()], observed_duration

    if frame_count == 2:
        kf0 = _frame_to_keyframe(uniform_samples[0], max_dim=max_dim)
        kf1 = _frame_to_keyframe(uniform_samples[1], max_dim=max_dim)
        return [kf0, kf1, kf1.copy()], observed_duration

    # Timestamp-based selection is used only if all 3 frames are distinct AND metadata matches observed duration
    duration_consistent = (
        duration_seconds is not None
        and observed_duration > 0.0
        and (observed_duration * 0.65) <= duration_seconds <= (observed_duration * 1.5)
    )
    use_timestamp_targets = (
        targets is not None
        and duration_consistent
        and all(f is not None for f in best_frames)
        and best_frames[0] is not best_frames[1]
        and best_frames[1] is not best_frames[2]
        and best_frames[0] is not best_frames[2]
    )
    if use_timestamp_targets:
        keyframes = [
            _frame_to_keyframe(best_frames[0], max_dim=max_dim),  # type: ignore[arg-type]
            _frame_to_keyframe(best_frames[1], max_dim=max_dim),  # type: ignore[arg-type]
            _frame_to_keyframe(best_frames[2], max_dim=max_dim),  # type: ignore[arg-type]
        ]
        return keyframes, observed_duration

    # Single-pass uniform index fallback using cached reservoir (plus final frame)
    if last_idx >= 0 and last_idx not in uniform_samples:
        uniform_samples[last_idx] = last_sample

    available_keys = sorted(uniform_samples.keys())
    idx0 = round(0.10 * (frame_count - 1))
    idx1 = round(0.50 * (frame_count - 1))
    idx2 = round(0.90 * (frame_count - 1))
    if idx1 <= idx0:
        idx1 = idx0 + 1
    if idx2 <= idx1:
        idx2 = min(frame_count - 1, idx1 + 1)
    desired_indices = [idx0, idx1, idx2]

    chosen_keys: list[int] = []
    remaining_keys = list(available_keys)
    for desired in desired_indices:
        if not remaining_keys:
            break
        nearest = min(remaining_keys, key=lambda k: abs(k - desired))
        chosen_keys.append(nearest)
        if len(available_keys) >= 3:
            remaining_keys.remove(nearest)

    chosen_keys.sort()
    while len(chosen_keys) < 3:
        chosen_keys.append(chosen_keys[-1])

    keyframes = [
        _frame_to_keyframe(uniform_samples[chosen_keys[0]], max_dim=max_dim),
        _frame_to_keyframe(uniform_samples[chosen_keys[1]], max_dim=max_dim),
        _frame_to_keyframe(uniform_samples[chosen_keys[2]], max_dim=max_dim),
    ]
    return keyframes, observed_duration


def _decode_audio_stream(
    container: av.container.InputContainer,
    audio_stream: AudioStream,
    timeout_seconds: float = MAX_PROCESSING_TIMEOUT_SECONDS,
    max_duration_seconds: float = MAX_AUDIO_DURATION_SECONDS,
    raise_on_error: bool = True,
    has_playable_video: bool | None = None,
) -> tuple[bool, np.ndarray | None, bytes | None]:
    """
    Decode, downmix to mono, resample to 16,000 Hz float32, clip to [-1.0, 1.0],
    and encode to 16-bit Mono PCM WAV bytes.
    Enforces wall-clock timeout, decoded duration cap, single-copy buffer allocation,
    and truncation/decode-error checks.
    """
    start_time = time.perf_counter()
    max_samples = int(max_duration_seconds * TARGET_AUDIO_SAMPLE_RATE)

    try:
        resampler = AudioResampler(
            format="fltp",
            layout="mono",
            rate=TARGET_AUDIO_SAMPLE_RATE,
        )
    except (PanicShieldError, MemoryError):
        raise
    except Exception as exc:
        raise AudioExtractionError(
            message=f"Failed to initialize audio resampler: {exc}",
            detail=str(exc),
        ) from exc

    audio_chunks: list[np.ndarray] = []
    total_samples = 0

    def _collect_resampled(resampled_frames: list[av.AudioFrame]) -> None:
        nonlocal total_samples
        for resampled_frame in resampled_frames:
            arr = resampled_frame.to_ndarray()
            if arr.ndim == 2:
                mono = arr[0] if arr.shape[0] == 1 else arr.mean(axis=0)
            elif arr.ndim > 2:
                mono = arr.reshape(-1)
            else:
                mono = arr
            mono_f32 = np.ascontiguousarray(mono, dtype=np.float32)
            if mono_f32.size == 0:
                continue
            total_samples += int(mono_f32.size)
            if total_samples > max_samples:
                raise PayloadTooLargeError(
                    message=f"Audio stream exceeds maximum allowed duration of {max_duration_seconds:.0f}s",
                    detail=f"decoded_samples={total_samples} > max_samples={max_samples}",
                )
            audio_chunks.append(mono_f32)

    try:
        for frame in container.decode(audio_stream):
            if time.perf_counter() - start_time > timeout_seconds:
                raise MediaProcessingTimeoutError("Media decoding timed out during audio stream extraction")
            _collect_resampled(resampler.resample(frame))
        _collect_resampled(resampler.resample(None))
    except (PanicShieldError, MemoryError):
        raise
    except Exception as exc:
        if raise_on_error or total_samples > 0:
            raise InvalidMediaError(
                message=f"Audio stream is corrupt or truncated: {exc}",
                detail=str(exc),
            ) from exc
        return False, None, None

    if total_samples == 0 or len(audio_chunks) == 0:
        return False, None, None

    # Validate decoded audio duration against container/stream duration metadata
    decoded_duration = float(total_samples) / float(TARGET_AUDIO_SAMPLE_RATE)
    if has_playable_video is None:
        has_playable_video = any(
            not _is_attached_pic_stream(vs, has_audio_stream=True, ext="")
            for vs in container.streams.video
        )
    adv_duration: float | None = None
    if (
        audio_stream.duration is not None
        and audio_stream.time_base is not None
        and audio_stream.duration > 0
    ):
        adv_duration = float(audio_stream.duration * audio_stream.time_base)
    elif (
        container.duration is not None
        and container.duration > 0
        and not has_playable_video
    ):
        adv_duration = float(container.duration) / float(av.time_base)

    if adv_duration is not None and adv_duration > 0.0:
        shortfall = adv_duration - decoded_duration
        tolerance = max(AUDIO_DURATION_TOLERANCE_MIN_SECONDS, AUDIO_DURATION_TOLERANCE_RATIO * adv_duration)
        if shortfall > tolerance:
            if raise_on_error or total_samples > 0:
                raise InvalidMediaError(
                    message=(
                        f"Truncated audio stream: decoded {decoded_duration:.2f}s "
                        f"but container advertised {adv_duration:.2f}s"
                    ),
                    detail=f"decoded_s={decoded_duration:.4f}, advertised_s={adv_duration:.4f}",
                )
            return False, None, None

    try:
        # Allocate single output array and copy chunks directly (avoids 3x memory copies)
        audio_samples_16k = np.empty(total_samples, dtype=np.float32)
        offset = 0
        for chunk in audio_chunks:
            chunk_len = int(chunk.size)
            audio_samples_16k[offset : offset + chunk_len] = chunk
            offset += chunk_len
        audio_chunks.clear()

        # Strictly clip to [-1.0, 1.0] in-place and reject non-finite (NaN/Inf) samples
        if not bool(np.all(np.isfinite(audio_samples_16k))):
            if raise_on_error or total_samples > 0:
                raise InvalidMediaError(
                    message="Audio stream contains non-finite (NaN or Inf) sample values",
                    detail="Non-finite PCM samples encountered during audio decoding",
                )
            return False, None, None

        np.clip(audio_samples_16k, -1.0, 1.0, out=audio_samples_16k)

        # Encode 16-bit Mono PCM WAV bytes in-memory
        bio = io.BytesIO()
        try:
            sf.write(bio, audio_samples_16k, TARGET_AUDIO_SAMPLE_RATE, format="WAV", subtype="PCM_16")
            audio_pcm_bytes = bio.getvalue()
        finally:
            bio.close()
    except (PanicShieldError, MemoryError):
        raise
    except Exception as exc:
        raise AudioExtractionError(
            message=f"Failed to extract or normalize audio stream: {exc}",
            detail=str(exc),
        ) from exc

    return True, audio_samples_16k, audio_pcm_bytes


def _process_container_media(
    file_bytes: bytes,
    clean_filename: str,
    client_language: str | None = "auto",
    candidate_media_type: str | None = None,
) -> PreprocessedMedia:
    """
    Process media containers (video or audio) using PyAV and tmpfs (`/dev/shm`) temporary files.
    Guarantees strict zero persistent disk I/O and unconditional resource cleanup in finally blocks.
    """
    # Validate structural container integrity for recognized container candidates before PyAV
    if candidate_media_type is not None:
        _validate_container_integrity(file_bytes, clean_filename)

    if not os.path.isdir(SHM_DIR):
        raise MediaStorageError(
            message="Temporary in-memory storage directory is unavailable",
            detail="Configured SHM_DIR does not exist",
        )

    ext = Path(clean_filename).suffix.lower() if clean_filename else ""
    suffix = _safe_temp_suffix(clean_filename)
    temp_path = ""
    av_open_options = {
        "protocol_whitelist": "file",
        "format_whitelist": ALLOWED_CONTAINER_DEMUXERS,
    }

    try:
        try:
            with tempfile.NamedTemporaryFile(dir=SHM_DIR, delete=False, suffix=suffix) as temp_file:
                temp_path = temp_file.name
                temp_file.write(file_bytes)
                temp_file.flush()
        except OSError as exc:
            clean_exc = _sanitize_error_message(exc, temp_path, clean_filename)
            raise MediaStorageError(
                message=f"Failed to buffer media payload in temporary in-memory storage: {clean_exc}",
                detail=clean_exc,
            ) from exc

        container: av.container.InputContainer | None = None
        try:
            try:
                container = av.open(temp_path, options=av_open_options)
            except MemoryError:
                raise
            except Exception as exc:
                clean_exc = _sanitize_error_message(exc, temp_path, clean_filename)
                if candidate_media_type is None:
                    raise UnsupportedFormatError(
                        message=f"Unsupported format for file: {clean_filename}",
                        detail=clean_exc,
                    ) from exc
                raise InvalidMediaError(
                    message=f"Invalid or corrupt media payload: {clean_exc}",
                    detail=clean_exc,
                ) from exc

            # Prevent PyAV single-image demuxers (*_pipe / image2) from turning still images into "video"
            fmt_name = (getattr(container.format, "name", "") or "").lower()
            if fmt_name == "image2" or fmt_name.endswith("_pipe"):
                if candidate_media_type is None:
                    raise UnsupportedFormatError(f"Unsupported format for file: {clean_filename}")
                raise InvalidMediaError(
                    f"Container '{clean_filename}' resolved to static image demuxer '{fmt_name}'"
                )

            has_audio_stream = len(container.streams.audio) > 0
            playable_video_streams = [
                vs for vs in container.streams.video
                if not _is_attached_pic_stream(vs, has_audio_stream=has_audio_stream, ext=ext)
            ]
            has_video_stream = len(playable_video_streams) > 0

            if not has_audio_stream and not has_video_stream:
                if candidate_media_type is None:
                    raise UnsupportedFormatError(f"Unsupported format for file: {clean_filename}")
                raise InvalidMediaError("Container contains no playable video or audio streams")

            # Determine resulting media_type from actual playable streams (ignoring attached cover art)
            media_type: str = "video" if has_video_stream else "audio"

            # Track combined A/V start time only when both modalities exist (preserves audio-only test mocks)
            av_start_time: float | None = None
            if has_audio_stream and has_video_stream:
                av_start_time = time.perf_counter()

            # 1. Process Audio Stream (if present)
            has_audio = False
            audio_samples_16k: np.ndarray | None = None
            audio_pcm_bytes: bytes | None = None

            if has_audio_stream:
                audio_stream = container.streams.audio[0]
                has_audio, audio_samples_16k, audio_pcm_bytes = _decode_audio_stream(
                    container,
                    audio_stream,
                    timeout_seconds=MAX_PROCESSING_TIMEOUT_SECONDS,
                    max_duration_seconds=MAX_AUDIO_DURATION_SECONDS,
                    raise_on_error=(media_type == "audio"),
                    has_playable_video=has_video_stream,
                )

            # 2. Process Modality Specifics
            keyframes: list[Image.Image] = []
            has_visual = False
            duration_seconds = 0.0

            if media_type == "video":
                video_stream = playable_video_streams[0]
                video_stream_pos = container.streams.video.index(video_stream)

                # Determine video metadata duration (prefer video stream duration over container)
                vid_duration: float | None = None
                if (
                    video_stream.duration is not None
                    and video_stream.time_base is not None
                    and video_stream.duration > 0
                ):
                    vid_duration = float(video_stream.duration * video_stream.time_base)
                elif container.duration is not None and container.duration > 0:
                    vid_duration = float(container.duration) / float(av.time_base)
                elif has_audio and audio_samples_16k is not None:
                    vid_duration = float(len(audio_samples_16k)) / float(TARGET_AUDIO_SAMPLE_RATE)

                # Reset container read position to beginning before keyframe decoding if audio ran first
                if has_audio_stream:
                    try:
                        container.seek(0)
                    except (av.FFmpegError, OSError, ValueError, RuntimeError) as seek_exc:
                        logger.debug("Container seek(0) failed (%s); reopening media container.", seek_exc)
                        try:
                            container.close()
                        except (av.FFmpegError, OSError, ValueError, RuntimeError) as close_exc:
                            logger.debug("Ignoring close error after seek failure: %s", close_exc)
                        container = None
                        try:
                            container = av.open(temp_path, options=av_open_options)
                        except MemoryError:
                            raise
                        except Exception as exc:
                            clean_exc = _sanitize_error_message(exc, temp_path, clean_filename)
                            raise InvalidMediaError(
                                message=f"Failed to reopen media container after seek failure: {clean_exc}",
                                detail=clean_exc,
                            ) from exc
                        if len(container.streams.video) <= video_stream_pos:
                            raise InvalidMediaError("Container contains no playable video stream")
                        video_stream = container.streams.video[video_stream_pos]

                remaining_timeout = MAX_PROCESSING_TIMEOUT_SECONDS
                if av_start_time is not None:
                    elapsed = time.perf_counter() - av_start_time
                    remaining_timeout = MAX_PROCESSING_TIMEOUT_SECONDS - elapsed
                    if remaining_timeout <= 0.0:
                        raise MediaProcessingTimeoutError("Media decoding timed out before video frame extraction")

                try:
                    keyframes, observed_duration = _extract_video_keyframes(
                        container=container,
                        video_stream=video_stream,
                        duration_seconds=vid_duration,
                        temp_path=temp_path,
                        max_dim=MAX_KEYFRAME_DIMENSION,
                        timeout_seconds=remaining_timeout,
                    )
                    has_visual = True
                except (PanicShieldError, MemoryError):
                    raise
                except Exception as exc:
                    clean_exc = _sanitize_error_message(exc, temp_path, clean_filename)
                    raise InvalidMediaError(
                        message=f"Failed to decode video frames: {clean_exc}",
                        detail=clean_exc,
                    ) from exc

                # Use accurate duration: if metadata duration is consistent with observed frames, use it;
                # otherwise use actual duration observed across decoded video frames.
                if (
                    vid_duration is not None
                    and observed_duration > 0.0
                    and (observed_duration * 0.5) <= vid_duration <= (observed_duration * 1.5)
                ):
                    duration_seconds = max(0.0, float(vid_duration))
                elif observed_duration > 0.0:
                    duration_seconds = max(0.0, float(observed_duration))
                elif vid_duration is not None and vid_duration > 0.0:
                    duration_seconds = max(0.0, float(vid_duration))
                elif has_audio and audio_samples_16k is not None:
                    duration_seconds = max(0.0, float(len(audio_samples_16k)) / float(TARGET_AUDIO_SAMPLE_RATE))
                else:
                    duration_seconds = 0.0

            elif media_type == "audio":
                has_visual = False
                keyframes = []
                if not has_audio or audio_samples_16k is None:
                    raise InvalidMediaError("Audio payload contains no decodable audio frames")
                duration_seconds = max(0.0, float(len(audio_samples_16k)) / float(TARGET_AUDIO_SAMPLE_RATE))

            return PreprocessedMedia(
                media_type=media_type,  # type: ignore[arg-type]
                has_audio=has_audio,
                has_visual=has_visual,
                duration_seconds=duration_seconds,
                audio_pcm_bytes=audio_pcm_bytes,
                audio_samples_16k=audio_samples_16k,
                keyframes=keyframes,
                client_language=client_language,
                original_filename=clean_filename,
                file_size_bytes=len(file_bytes),
            )

        finally:
            if container is not None:
                try:
                    container.close()
                except (av.FFmpegError, OSError, ValueError, RuntimeError) as close_exc:
                    logger.debug("Ignoring container close error during cleanup: %s", close_exc)

    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def preprocess_media(
    file_bytes: bytes | bytearray | memoryview,
    filename: str,
    client_language: str = "auto",
) -> PreprocessedMedia:
    """
    Main entry point for WhatsApp Panic Shield media preprocessing pipeline.

    Validates payload integrity and size budgets, sniffs content magic bytes before falling
    back to extension hints, executes zero-persistent-disk-I/O decoding via `/dev/shm`,
    resamples audio to 16 kHz mono float32 PCM, downmixes multichannel audio,
    and extracts EXIF/display-orientation-corrected RGB keyframes normalized to <= 512 px.
    """
    # Rule A: Payload validation & boundary size limit
    if file_bytes is None:
        raise InvalidMediaError("Empty media file received")

    if not isinstance(file_bytes, (bytes, bytearray, memoryview)):
        raise InvalidMediaError(
            message="Invalid media payload type; expected bytes-like object",
            detail=f"Unsupported payload type: {type(file_bytes).__name__}",
        )

    payload_size = file_bytes.nbytes if isinstance(file_bytes, memoryview) else len(file_bytes)
    if payload_size == 0:
        raise InvalidMediaError("Empty media file received")

    if payload_size > MAX_UPLOAD_BYTES:
        raise PayloadTooLargeError(
            message=f"Payload size ({payload_size} bytes) exceeds maximum limit of {MAX_UPLOAD_BYTES} bytes",
            detail=f"file_size_bytes={payload_size}, max_upload_bytes={MAX_UPLOAD_BYTES}",
        )

    if not isinstance(file_bytes, bytes):
        file_bytes = bytes(file_bytes)

    clean_filename = _sanitize_filename(filename)
    ext = Path(clean_filename).suffix.lower() if clean_filename else ""

    # Sniff magic numbers FIRST so content determines modality even when extension lies
    magic_type = _detect_magic_media_type(file_bytes[:512])

    if magic_type == "unsupported_image":
        raise UnsupportedFormatError(f"Unsupported format for file: {clean_filename}")

    if magic_type == "image":
        return _process_static_image(file_bytes, clean_filename, client_language)

    if magic_type in ("video", "audio"):
        return _process_container_media(
            file_bytes=file_bytes,
            clean_filename=clean_filename,
            client_language=client_language,
            candidate_media_type=magic_type,
        )

    # Leading bytes unrecognized: consult file extension as secondary hint
    if ext in IMAGE_EXTENSIONS:
        return _process_static_image(file_bytes, clean_filename, client_language)

    if ext in VIDEO_EXTENSIONS:
        return _process_container_media(
            file_bytes=file_bytes,
            clean_filename=clean_filename,
            client_language=client_language,
            candidate_media_type="video",
        )

    if ext in AUDIO_EXTENSIONS:
        return _process_container_media(
            file_bytes=file_bytes,
            clean_filename=clean_filename,
            client_language=client_language,
            candidate_media_type="audio",
        )

    # Both magic bytes and extension unrecognized: single-pass Image then PyAV container probe
    try:
        return _process_static_image(
            file_bytes,
            clean_filename,
            client_language,
            raise_unidentified=True,
        )
    except Image.UnidentifiedImageError:
        pass

    try:
        return _process_container_media(
            file_bytes=file_bytes,
            clean_filename=clean_filename,
            client_language=client_language,
            candidate_media_type=None,
        )
    except (PanicShieldError, MemoryError):
        raise
    except Exception as exc:
        raise UnsupportedFormatError(
            message=f"Unsupported format for file: {clean_filename}",
            detail=str(exc),
        ) from exc
