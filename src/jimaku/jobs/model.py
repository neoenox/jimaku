"""ジョブのデータ構造。"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..pipeline import RunOptions
    from ..subtitle import SubtitleStyle

#: ジョブの状態
QUEUED = "queued"
RUNNING = "running"
DONE = "done"
ERROR = "error"
CANCELLED = "cancelled"
FINISHED = frozenset({DONE, ERROR, CANCELLED})


class QueueFull(RuntimeError):
    """待機ジョブが上限に達している。"""


class JobActive(RuntimeError):
    """そのジョブは既に実行中または待機中。"""


@dataclass
class Job:
    id: str
    filename: str
    workdir: Path
    status: str = QUEUED
    progress: float = 0.0
    message: str = "待機中"
    error: str | None = None
    files: dict[str, str] = field(default_factory=dict)
    paths: dict[str, Path] = field(default_factory=dict)
    cues: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    options: RunOptions | None = None
    source: Path | None = None
    mode: str = "full"  # full = 認識から / burn = 焼き込みのみ
    cancel: threading.Event = field(default_factory=threading.Event)
    #: 削除要求済み。ワーカーが止まるまでファイルは消さない。
    delete_requested: bool = False

    @property
    def finished(self) -> bool:
        return self.status in FINISHED

    def style(self) -> SubtitleStyle | None:
        if self.options is None or self.options.style is None:
            return None
        return self.options.style.normalized()

    def file_urls(self) -> dict[str, str]:
        """``/api/jobs/{id}/files/{key}`` の URL 群。"""
        return {key: f"/api/jobs/{self.id}/files/{key}" for key in self.paths}

    def public(self) -> dict[str, Any]:
        style = self.style()
        layout = None
        if style is not None:
            w = int(self.stats.get("width") or 0)
            h = int(self.stats.get("height") or 0)
            if w and h:
                layout = style.layout(w, h).to_dict()
        return {
            "id": self.id,
            "filename": self.filename,
            "status": self.status,
            "progress": round(self.progress, 4),
            "message": self.message,
            "error": self.error,
            "files": self.files,
            "cues": self.cues,
            "stats": self.stats,
            "style": style.to_dict() if style else None,
            "layout": layout,
            "mode": self.mode,
            "created": round(self.created, 3),
            "updated": round(self.updated, 3),
            "can_retry": bool(self.source and self.source.is_file()),
            "can_reburn": bool(self.cues)
            and self.source is not None
            and self.source.is_file(),
        }
