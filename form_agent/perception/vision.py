import base64
import logging
from io import BytesIO

from openai import OpenAI

logger = logging.getLogger(__name__)

# VLMs don't need pixel-perfect screenshots — resize if wider than this.
_VLM_MAX_WIDTH = 1500


class VLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 15.0,
        max_retries: int = 1,
    ):
        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key or "none",
            timeout=timeout,
            max_retries=max_retries,
        )
        self.model = model

    def describe(self, image, prompt: str, system: str | None = None) -> str | None:
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append(
            {"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": self._to_data_url(image)}},
            ]}
        )
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages  # type: ignore[arg-type]
        )
        return resp.choices[0].message.content

    @staticmethod
    def _to_data_url(image) -> str:
        image = _maybe_resize(image)
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"


def _maybe_resize(image):
    """Downscale wide screenshots so the VLM payload stays reasonable."""
    w, h = image.size
    if w <= _VLM_MAX_WIDTH:
        return image
    ratio = _VLM_MAX_WIDTH / w
    new_size = (_VLM_MAX_WIDTH, int(h * ratio))
    logger.debug("Resizing screenshot for VLM: %dx%d → %dx%d", w, h, *new_size)
    return image.resize(new_size, image.LANCZOS if hasattr(image, "LANCZOS") else 1)
