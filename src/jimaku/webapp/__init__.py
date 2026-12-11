"""HTTP 層の土台 (認証・Host 検証・エラーの HTTP 写像)。

設定とドメインのエラーは HTTP 非依存の :mod:`jimaku.config` /
:mod:`jimaku.errors` に置き, ここには **HTTP にしか存在しない都合**だけを
置く。これでサービス層が Web 層へ依存しない。
"""

from __future__ import annotations

__all__ = ["http_errors", "security"]
