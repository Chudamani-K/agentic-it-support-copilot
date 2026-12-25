"""UI configuration: the API address and a few timeouts. No secrets, no `.env`, only process environment variables."""
import os
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

DEFAULT_API_URL = "http://127.0.0.1:8000"


class UiConfigError(ValueError):
    """The configuration is unusable (shown on the page instead of starting a broken UI)."""


@dataclass(frozen=True)
class UiConfig:
    api_base_url: str = DEFAULT_API_URL
    timeout_s: float = 30.0            # ordinary calls
    chat_timeout_s: float = 330.0      # POST /chat: longer than the slowest answer seen live (302 s: lock wait + several model calls)
    eval_timeout_s: float = 600.0      # POST /evaluation/run takes about a minute with the real models
    health_timeout_s: float = 3.0      # the sidebar health badge must never make the page hang
    max_upload_mb: int = 20            # a hint to reject obviously too large files early; the API enforces its own limit
    allowed_extensions: tuple[str, ...] = ("pdf", "docx", "txt")

    @property
    def api_host(self) -> str:
        """host[:port] for display; never a path, a query or credentials."""
        return urlsplit(self.api_base_url).netloc


def validate_api_url(raw: str) -> str:
    url = (raw or "").strip().rstrip("/")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise UiConfigError("COPILOT_API_URL must look like http://127.0.0.1:8000")
    if parts.username or parts.password:
        raise UiConfigError("COPILOT_API_URL must not contain credentials")
    if parts.query or parts.fragment or parts.path not in ("", "/"):
        raise UiConfigError("COPILOT_API_URL must be just the server address (no path, query or fragment)")
    return f"{parts.scheme}://{parts.netloc}"


def _number(env: Mapping[str, str], name: str, default: float, low: float, high: float) -> float:
    raw = env.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError:
        raise UiConfigError(f"{name} must be a number") from None
    if not low <= value <= high:
        raise UiConfigError(f"{name} must be between {low} and {high}")
    return value


def load_config(env: Mapping[str, str] | None = None) -> UiConfig:
    env = os.environ if env is None else env
    return UiConfig(
        api_base_url=validate_api_url(env.get("COPILOT_API_URL") or DEFAULT_API_URL),
        chat_timeout_s=_number(env, "COPILOT_UI_CHAT_TIMEOUT_S", UiConfig.chat_timeout_s, 5.0, 900.0),
        max_upload_mb=int(_number(env, "COPILOT_UI_MAX_UPLOAD_MB", 20, 1, 500)))
