"""Swappable OCR backends — same interface, different engines.

Three pieces:
  - ``BaseOCR`` ABC with a single ``read(image)`` method.
  - ``PaddleOCRReader`` — local PaddleOCR (offline, needs ``pip install form-agent[paddle]``).
  - ``OCRSpaceReader`` — ocr.space cloud API (online, zero local deps beyond httpx).
  - ``create_ocr(config)`` — factory that picks the right backend from config.

Every implementation returns the canonical format::

    [{"text": str, "bbox": [[x0,y0],[x1,y0],[x1,y1],[x0,y1]], "confidence": float}, ...]

``confidence`` is the backend's own per-line recognition score in [0, 1] when
available (PaddleOCR provides one); backends that don't provide one (e.g.
ocr.space's free tier) omit the key, and callers should default to 1.0.
"""

from __future__ import annotations

import base64
import io
import logging
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseOCR(ABC):
    """Abstract OCR backend.  All implementations must return the same
    line-level structure: ``[{"text": str, "bbox": [[x0,y0],[x1,y0],[x1,y1],[x0,y1]]}]``.

    *max_image_bytes* sets the per-provider upload ceiling.  Screenshots that
    exceed it are auto-compressed (JPEG → downscale) before submission.
    """

    def __init__(self, *, max_image_bytes: int = 1_000_000):
        self.max_image_bytes = max_image_bytes

    @abstractmethod
    def read(self, image: Any) -> list[dict[str, Any]]:
        """Run OCR on a PIL Image and return lines with bounding boxes."""

    # -- compression helpers ------------------------------------------------

    def _compress_if_needed(self, image: Any) -> Any:
        """Return *image* as-is if it fits, or a compressed copy otherwise."""
        if self._png_size(image) <= self.max_image_bytes:
            return image
        logger.info(
            "Screenshot too large for OCR (%d bytes > %d limit) — compressing",
            self._png_size(image),
            self.max_image_bytes,
        )
        return self._compress(image, self.max_image_bytes)

    @staticmethod
    def _png_size(image: Any) -> int:
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        return buf.tell()

    @staticmethod
    def _compress(image: Any, max_bytes: int) -> Any:
        """Progressively compress *image* until it fits within *max_bytes*.

        Strategy: optimised PNG first (lossless, best for OCR text), then
        high-quality JPEG, then downscale + JPEG if still too large.
        """
        from PIL import Image  # noqa: F811

        # Ensure RGB (no alpha channel bloat).
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Step 1: optimised PNG (lossless — preserves text sharpness).
        buf = io.BytesIO()
        image.save(buf, format="PNG", optimize=True)
        if buf.tell() <= max_bytes:
            buf.seek(0)
            return Image.open(buf)

        # Step 2: high-quality JPEG at decreasing quality levels.
        for quality in (90, 80, 70):
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=quality, optimize=True)
            if buf.tell() <= max_bytes:
                buf.seek(0)
                return Image.open(buf)

        # Step 3: downscale + JPEG.
        w, h = image.size
        for scale in (0.75, 0.5, 0.35, 0.25):
            resized = image.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            resized.save(buf, format="JPEG", quality=60, optimize=True)
            if buf.tell() <= max_bytes:
                buf.seek(0)
                return Image.open(buf)

        # Last resort: return the smallest version we have.
        logger.warning("Could not compress image below %d bytes", max_bytes)
        buf.seek(0)
        return Image.open(buf)


# ---------------------------------------------------------------------------
# PaddleOCR (local, offline)
# ---------------------------------------------------------------------------

class PaddleOCRReader(BaseOCR):
    """PaddleOCR backend — fast local OCR, no network required.

    Requires the ``paddle`` extras::

        pip install form-agent[paddle]
    """

    def __init__(self, lang: str = "en", *, max_image_bytes: int = 1_000_000):
        super().__init__(max_image_bytes=max_image_bytes)
        self.lang = lang
        try:
            from paddleocr import PaddleOCR  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "PaddleOCR is not installed.  "
                "Install it with: pip install form-agent[paddle]"
            ) from exc
        # enable_mkldnn=False avoids a oneDNN executor crash on PaddlePaddle 3.x
        # (NotImplementedError: ConvertPirAttribute2RuntimeAttribute ...).
        #
        # doc_orientation_classify/doc_unwarping/textline_orientation are for
        # photos of paper documents (crooked scans, curled pages). A browser
        # screenshot is already flat and axis-aligned, so these stages are
        # pure overhead — and doc_unwarping's geometric "correction" can
        # distort clean rendered text enough to break detection entirely.
        # The "small" det/rec models trade a little accuracy for faster CPU
        # inference vs. the "medium" default, which is fine for crisp
        # rendered UI text (not scans or handwriting). PP-OCRv6 has no
        # "mobile" tier — only medium/small/tiny.
        self._engine = PaddleOCR(
            lang=lang,
            enable_mkldnn=False,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_detection_model_name="PP-OCRv6_small_det",
            text_recognition_model_name="PP-OCRv6_small_rec",
        )

    def read(self, image: Any) -> list[dict[str, Any]]:
        import numpy as np

        image = self._compress_if_needed(image)
        arr = np.array(image)
        lines: list[dict[str, Any]] = []
        try:
            # PaddleOCR >= 3.x: .predict() returns dict-like OCRResult
            # objects (no attribute access — only __getitem__/.get(), so
            # getattr(r, "rec_texts", None) silently yields None here).
            # rec_polys (not dt_polys, which is the raw pre-recognition
            # detection set) is the one length-aligned with rec_texts.
            results = list(self._engine.predict(arr))
            for r in results:
                texts = r.get("rec_texts") or []
                polys = r.get("rec_polys") or []
                scores = r.get("rec_scores") or []
                for i, (text, poly) in enumerate(zip(texts, polys)):
                    if not text.strip():
                        continue
                    bbox = [[int(c) for c in pt] for pt in poly]
                    conf = float(scores[i]) if i < len(scores) else 1.0
                    lines.append({"text": text.strip(), "bbox": bbox, "confidence": conf})
        except (TypeError, NotImplementedError):
            # PaddleOCR 2.x: .ocr() returns [[[box, (text, conf)], ...]]
            raw = self._engine.ocr(arr, cls=True)
            for group in (raw or []):
                for item in (group or []):
                    box, (text, _conf) = item[0], item[1]
                    if not text.strip():
                        continue
                    bbox = [[int(c) for c in pt] for pt in box]
                    lines.append({"text": text.strip(), "bbox": bbox, "confidence": float(_conf)})
        return lines


# ---------------------------------------------------------------------------
# ocr.space (cloud, online)
# ---------------------------------------------------------------------------

_OCR_SPACE_URL = "https://api.ocr.space/parse/image"
_FREE_KEY = "K85603585788957"

# ocr.space uses ISO 639-2 language codes; map common ISO 639-1 inputs.
_LANG_MAP = {
    "en": "eng", "de": "ger", "fr": "fre", "es": "spa",
    "it": "ita", "pt": "por", "nl": "dut", "ja": "jpn",
    "ko": "kor", "zh": "chs", "ru": "rus", "ar": "ara",
    "hi": "hin", "th": "tha", "vi": "vie", "pl": "pol",
    "sv": "swe", "da": "dan", "no": "nor", "fi": "fin",
}


def _normalize_lang(lang: str) -> str:
    """Convert ISO 639-1 ('en') to ISO 639-2 ('eng') for ocr.space."""
    if len(lang) == 2:
        return _LANG_MAP.get(lang.lower(), lang)
    return lang


class OCRSpaceReader(BaseOCR):
    """ocr.space cloud API — no local model, needs internet.

    Free tier (public demo key) is rate-limited but zero-config.
    API docs: https://ocr.space/ocrapi-freekey
    """

    def __init__(self, lang: str = "en", api_key: str | None = None, *, max_image_bytes: int = 1_000_000):
        super().__init__(max_image_bytes=max_image_bytes)
        self.lang = _normalize_lang(lang)
        self.api_key = api_key or _FREE_KEY

    def read(self, image: Any) -> list[dict[str, Any]]:
        import httpx

        image = self._compress_if_needed(image)
        b64 = _image_to_jpeg_base64(image)
        payload = {
            "base64Image": f"data:image/jpeg;base64,{b64}",
            "language": self.lang,
            "OCREngine": "2",
            "scale": "true",
            "isTable": "true",
        }
        headers = {"apikey": self.api_key}

        try:
            resp = httpx.post(_OCR_SPACE_URL, data=payload, headers=headers, timeout=30.0)
            resp.raise_for_status()
        except Exception:
            logger.warning("ocr.space API call failed", exc_info=True)
            return []

        data = resp.json()
        if data.get("IsErroredOnProcessing"):
            errors = data.get("ErrorMessage") or []
            logger.warning("ocr.space processing error: %s", "; ".join(errors))
            return []
        if data.get("OCRExitCode") not in (None, 1):
            logger.warning("ocr.space OCRExitCode=%s", data.get("OCRExitCode"))
            return []
        return _parse_response(data)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _image_to_base64(image: Any) -> str:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _image_to_jpeg_base64(image: Any, quality: int = 85) -> str:
    """Encode a PIL Image as JPEG base64 — much smaller than PNG for screenshots."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_response(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract line-level text + bounding boxes from the ocr.space JSON response."""
    lines: list[dict[str, Any]] = []
    for parsed in data.get("ParsedResults") or []:
        overlay = parsed.get("TextOverlay") or {}
        for line_info in overlay.get("Lines") or []:
            text = (line_info.get("LineText") or "").strip()
            if not text:
                continue
            words = line_info.get("Words") or []
            if words:
                bbox = _words_to_bbox(words)
            else:
                continue
            lines.append({"text": text, "bbox": bbox})
    return lines


def _words_to_bbox(words: list[dict[str, Any]]) -> list[list[int]]:
    """Compute a 4-point polygon bbox from ocr.space word rectangles."""
    lefts = [w["Left"] for w in words]
    tops = [w["Top"] for w in words]
    rights = [w["Left"] + w["Width"] for w in words]
    bottoms = [w["Top"] + w["Height"] for w in words]
    x0, y0 = int(min(lefts)), int(min(tops))
    x1, y1 = int(max(rights)), int(max(bottoms))
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_ocr(config: Any) -> BaseOCR | None:
    """Build the OCR backend selected by ``config.ocr_provider``.

    Returns ``None`` when OCR is globally disabled (``config.ocr_enabled``).
    Raises ``ImportError`` for providers whose dependencies are missing.
    """
    if not getattr(config, "ocr_enabled", True):
        return None
    provider = getattr(config, "ocr_provider", "ocr_space")
    lang = getattr(config, "ocr_language", "en")
    max_bytes = getattr(config, "ocr_max_image_bytes", 1_000_000)

    if provider == "paddle":
        return PaddleOCRReader(lang=lang, max_image_bytes=max_bytes)
    if provider == "ocr_space":
        return OCRSpaceReader(
            lang=lang,
            api_key=getattr(config, "ocr_api_key", None),
            max_image_bytes=max_bytes,
        )
    raise ValueError(
        f"Unknown ocr_provider: {provider!r}. "
        f"Valid options: {', '.join(sorted(['ocr_space', 'paddle']))}"
    )
