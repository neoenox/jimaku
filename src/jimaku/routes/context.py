"""ルーターが必要とする依存の束。

サブモジュールが ``jimaku.routes`` 本体を読み返さないよう, ここに独立させる
(``__init__`` の読み込み順に依存しない)。
"""

from __future__ import annotations

from dataclasses import dataclass

from ..jobs import JobStore
from ..services import JobService, MediaService, StyleService, SubtitleService
from ..webapp.settings import Settings


@dataclass(frozen=True)
class Context:
    settings: Settings
    store: JobStore
    jobs: JobService
    media: MediaService
    subtitles: SubtitleService
    styles: StyleService
