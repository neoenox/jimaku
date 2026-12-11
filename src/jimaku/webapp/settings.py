"""Web UI の設定値と上限。

既定値はここに集約し, CLI / サーバ / テストから同じものを見る。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..asr import DEFAULT_MODEL
from ..audio import AUDIO_SUFFIXES, VIDEO_SUFFIXES

ALLOWED_SUFFIXES = VIDEO_SUFFIXES | AUDIO_SUFFIXES
SUBTITLE_FORMATS = ("srt", "vtt", "txt", "ass")

#: Host ヘッダ検証で許可するローカル名 (bind 先ではない)
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})

DEFAULT_MAX_UPLOAD_BYTES = 4 * 1024**3
DEFAULT_MAX_QUEUE = 8
DEFAULT_KEEP_JOBS = 20
DEFAULT_TTL_HOURS = 24.0
MIN_FREE_BYTES = 1 * 1024**3

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@dataclass(frozen=True)
class Settings:
    """アプリ全体の設定。生成後に変更しない。"""

    outdir: Path
    web_dir: Path = WEB_DIR
    default_model: str = DEFAULT_MODEL
    default_language: str | None = "ja"
    burn: bool = False
    device: str = "auto"
    token: str | None = None
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    max_queue: int = DEFAULT_MAX_QUEUE
    keep_jobs: int = DEFAULT_KEEP_JOBS
    ttl_hours: float = DEFAULT_TTL_HOURS
    extra_hosts: tuple[str, ...] = ()

    @property
    def jobs_root(self) -> Path:
        return self.outdir / "jobs"

    @property
    def allowed_hosts(self) -> frozenset[str]:
        """Host ヘッダ検証で許可する集合。"""
        extra = {h.strip().lower() for h in self.extra_hosts if h}
        return frozenset(LOOPBACK_HOSTS | extra)

    @property
    def auth_required(self) -> bool:
        return bool(self.token)

    def public_defaults(self) -> dict[str, object]:
        """``/api/health`` が返す既定値。"""
        return {
            "model": self.default_model,
            "language": self.default_language,
            "burn": self.burn,
            "device": self.device,
            "max_upload_bytes": self.max_upload_bytes,
            "max_queue": self.max_queue,
            "auth_required": self.auth_required,
        }
