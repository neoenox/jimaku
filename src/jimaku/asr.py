"""faster-whisper による音声認識。

- モデルはプロセス内でキャッシュ (2本目以降はロード不要)
- 端末 (GPU) と量子化を自動選択
- 単語タイムスタンプを必ず取得する (字幕タイミングの精度に直結)
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .cue import Word

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)

ProgressCB = Callable[[float, str], None]

# 日本語に強いモデルのプリセット
MODEL_PRESETS: dict[str, str] = {
    "tiny": "tiny",
    "base": "base",
    "small": "small",
    "medium": "medium",
    "large-v2": "large-v2",
    "large-v3": "large-v3",
    "turbo": "large-v3-turbo",
    # 日本語ファインチューン (句読点が付きやすく字幕向き)
    "kotoba": "kotoba-tech/kotoba-whisper-v2.0-faster",
}

DEFAULT_MODEL = "large-v3"

# 目安の VRAM 消費 (MB)
_VRAM_HINT = {
    "tiny": 400,
    "base": 500,
    "small": 900,
    "medium": 2200,
    "large-v2": 3600,
    "large-v3": 3800,
    "large-v3-turbo": 2400,
    "kotoba-tech/kotoba-whisper-v2.0-faster": 3800,
}


@dataclass
class TranscribeOptions:
    language: str | None = "ja"
    task: str = "transcribe"
    beam_size: int = 5
    vad: bool = True
    vad_min_silence_ms: int = 300
    initial_prompt: str | None = None
    condition_on_previous_text: bool = False
    temperature: float = 0.0
    no_speech_threshold: float = 0.6
    compression_ratio_threshold: float = 2.4


def resolve_model_id(name: str) -> str:
    return MODEL_PRESETS.get(name, name)


def model_is_cached(model_id: str) -> bool:
    """モデルがすでにダウンロード済みかどうかをざっくり判定する。"""
    # faster-whisper の短縮名 → Hugging Face のリポジトリ
    repo = {
        "tiny": "Systran/faster-whisper-tiny",
        "base": "Systran/faster-whisper-base",
        "small": "Systran/faster-whisper-small",
        "medium": "Systran/faster-whisper-medium",
        "large-v1": "Systran/faster-whisper-large-v1",
        "large-v2": "Systran/faster-whisper-large-v2",
        "large-v3": "Systran/faster-whisper-large-v3",
        "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    }.get(model_id, model_id)

    name = "models--" + repo.replace("/", "--")
    try:
        from huggingface_hub.constants import HF_HUB_CACHE
    except ImportError:
        return True
    base = Path(HF_HUB_CACHE) / name
    if not base.is_dir():
        return False
    return not any(base.rglob("*.incomplete"))


def vram_total_mb() -> int:
    """GPU の合計 VRAM (MB)。取得できなければ 0。"""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return 0
    try:
        res = subprocess.run(
            [exe, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
        return int((res.stdout or "").strip().splitlines()[0].strip())
    except (OSError, IndexError, ValueError, subprocess.SubprocessError):
        return 0


def cuda_available() -> bool:
    with contextlib.suppress(Exception):
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    return False


def pick_device(preferred: str = "auto") -> tuple[str, str]:
    """(device, compute_type) を返す。"""
    if preferred == "cpu":
        return "cpu", "int8"
    if preferred == "cuda":
        return "cuda", "float16"
    if cuda_available():
        return "cuda", "float16"
    return "cpu", "int8"


# モデルはプロセス内で共有する (2本目以降のロードを省く)
_MODEL_CACHE: dict[tuple[str, str, str], object] = {}


class Transcriber:
    """WhisperModel の薄いラッパ。モデルはモジュールレベルでキャッシュする。"""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        device: str = "auto",
        compute_type: str | None = None,
        download_root: Path | None = None,
        cpu_threads: int = 0,
    ) -> None:
        self.model_id = resolve_model_id(model)
        self.device, default_ct = pick_device(device)
        self.compute_type = compute_type or default_ct
        self.download_root = download_root
        self.cpu_threads = cpu_threads or min(8, os.cpu_count() or 4)
        self._model = None

    # -- モデル --------------------------------------------------------

    def _cache_key(self) -> tuple[str, str, str]:
        return (self.model_id, self.device, self.compute_type)

    def load(self) -> object:
        if self._model is not None:
            return self._model

        cached = _MODEL_CACHE.get(self._cache_key())
        if cached is not None:
            logger.debug("モデルをキャッシュから再利用: %s", self._cache_key())
            self._model = cached
            return cached

        from faster_whisper import WhisperModel

        kwargs: dict[str, object] = {
            "device": self.device,
            "compute_type": self.compute_type,
            "cpu_threads": self.cpu_threads,
        }
        if self.download_root:
            kwargs["download_root"] = str(self.download_root)

        logger.info(
            "Whisper モデルを読み込み中: %s (device=%s, compute=%s)",
            self.model_id,
            self.device,
            self.compute_type,
        )
        if not model_is_cached(self.model_id):
            print(
                f"  ※ 初回実行のためモデルをダウンロード中: {self.model_id}\n"
                "     ネットワークにより数分〜数十分かかります。\n"
                "     急ぐ場合は -m turbo / -m small を試してください。",
                file=sys.stderr,
                flush=True,
            )
        if self.device == "cuda":
            needed = _VRAM_HINT.get(self.model_id, 0)
            total = vram_total_mb()
            if needed and total and needed > total * 0.92:
                logger.warning(
                    "VRAM が不足する可能性があります (%dMB 中 %dMB 必要)。"
                    "--compute-type int8_float16 を推奨します。",
                    total,
                    needed,
                )
        try:
            model = WhisperModel(self.model_id, **kwargs)
        except Exception:
            if self.device != "cuda":
                raise
            logger.warning("GPU での初期化に失敗したため CPU (int8) に切り替えます", exc_info=True)
            self.device, self.compute_type = "cpu", "int8"
            kwargs["device"] = "cpu"
            kwargs["compute_type"] = "int8"
            model = WhisperModel(self.model_id, **kwargs)

        # フォールバック後の実際の device / compute_type でキャッシュする。
        # (初期化前にキーを作ると GPU 用キーに CPU モデルが入ってしまう)
        _MODEL_CACHE[self._cache_key()] = model
        self._model = model
        logger.info(
            "モデル準備完了: %s (device=%s, compute=%s)",
            self.model_id,
            self.device,
            self.compute_type,
        )
        return model

    # -- 認識 ----------------------------------------------------------

    def transcribe(
        self,
        audio: Path | np.ndarray,
        opts: TranscribeOptions | None = None,
        *,
        duration: float | None = None,
        progress: ProgressCB | None = None,
    ) -> list[Word]:
        opts = opts or TranscribeOptions()
        model = self.load()

        kwargs: dict[str, object] = {
            "language": opts.language,
            "task": opts.task,
            "beam_size": opts.beam_size,
            "word_timestamps": True,
            "condition_on_previous_text": opts.condition_on_previous_text,
            "temperature": opts.temperature,
            "no_speech_threshold": opts.no_speech_threshold,
            "compression_ratio_threshold": opts.compression_ratio_threshold,
        }
        if opts.initial_prompt:
            kwargs["initial_prompt"] = opts.initial_prompt
        if opts.vad:
            kwargs["vad_filter"] = True
            kwargs["vad_parameters"] = {
                "min_silence_duration_ms": opts.vad_min_silence_ms,
            }

        segments, info = model.transcribe(audio, **kwargs)  # type: ignore[attr-defined]
        total = duration or float(getattr(info, "duration", 0.0) or 0.0)

        words: list[Word] = []
        for seg in segments:
            if progress and total > 0:
                progress(min(1.0, max(0.0, seg.end / total)), f"認識中 {seg.end:.0f}s")
            seg_words = getattr(seg, "words", None)
            if seg_words:
                for w in seg_words:
                    words.append(
                        Word(
                            start=float(w.start),
                            end=float(w.end),
                            text=w.word,
                            prob=float(getattr(w, "probability", 1.0) or 0.0),
                        )
                    )
            else:
                words.append(
                    Word(start=float(seg.start), end=float(seg.end), text=seg.text)
                )

        if progress:
            progress(1.0, "認識完了")
        logger.info("認識した単語数: %d", len(words))
        return words

