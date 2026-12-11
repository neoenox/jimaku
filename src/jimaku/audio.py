"""ffmpeg / ffprobe を使った音声抽出とメディア情報の取得。

PyAV を介さず ffmpeg のパイプでデコードするので,
コーデックやコンテナの差異で詰まりにくい。
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

SAMPLE_RATE = 16000
AUDIO_SUFFIXES = {
    ".wav",
    ".mp3",
    ".m4a",
    ".aac",
    ".flac",
    ".ogg",
    ".opus",
    ".wma",
}

VIDEO_SUFFIXES = {
    ".mp4",
    ".m4v",
    ".mov",
    ".mkv",
    ".webm",
    ".avi",
    ".wmv",
    ".flv",
    ".ts",
    ".m2ts",
    ".mpg",
    ".mpeg",
    ".ogv",
}


class FFmpegNotFound(RuntimeError):
    pass


def _which(name: str) -> str:
    exe = shutil.which(name)
    if not exe:
        raise FFmpegNotFound(
            f"{name} が見つかりません。FFmpeg をインストールして PATH に追加してください。"
        )
    return exe


def has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


@dataclass
class MediaInfo:
    path: Path
    duration: float
    width: int = 0
    height: int = 0
    has_video: bool = False
    has_audio: bool = False
    fps: float = 0.0
    rotation: int = 0

    @property
    def display_width(self) -> int:
        return self.height if self.rotation in (90, 270) else self.width

    @property
    def display_height(self) -> int:
        return self.width if self.rotation in (90, 270) else self.height


def _ffprobe_json(path: Path) -> dict:
    """ffprobe の出力を JSON として取得する。"""
    cmd = [
        _which("ffprobe"),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, check=False)
    if res.returncode != 0:
        detail = res.stderr.decode("utf-8", "replace")[:500]
        raise RuntimeError(f"メディアを読み込めませんでした: {path}\n{detail}")
    raw = res.stdout.decode("utf-8", "replace").strip() or "{}"
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe の出力を解釈できませんでした: {path}") from exc


def _to_float(value: object) -> float:
    """数値として読めなければ 0.0 (壊れたメタデータで落とさない)。

    ``inf`` / ``nan`` も 0.0 に寄せる。後段の ``int()`` が
    OverflowError / ValueError を出さないようにするため。
    """
    try:
        number = float(value or 0)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _parse_fps(rate: object) -> float:
    """``30000/1001`` 形式のフレームレートを数値にする。"""
    num, _, den = str(rate or "0/1").partition("/")
    denominator = _to_float(den or 1)
    if not denominator:
        return 0.0
    return _to_float(num) / denominator


def _parse_rotation(stream: dict) -> int:
    """side_data か ``tags.rotate`` から回転角 (0〜359) を得る。"""
    for side in stream.get("side_data_list") or []:
        if "rotation" in side:
            return int(_to_float(side["rotation"])) % 360
    return int(_to_float((stream.get("tags") or {}).get("rotate"))) % 360


def _apply_video(info: MediaInfo, stream: dict) -> None:
    info.has_video = True
    info.width = int(_to_float(stream.get("width")))
    info.height = int(_to_float(stream.get("height")))
    info.fps = _parse_fps(stream.get("avg_frame_rate") or stream.get("r_frame_rate"))
    info.rotation = _parse_rotation(stream)


def _apply_audio(info: MediaInfo, stream: dict) -> None:
    info.has_audio = True
    # コンテナに duration が無い場合だけ, 音声ストリームの値で補う
    if not info.duration:
        info.duration = _to_float(stream.get("duration"))


def probe(path: Path) -> MediaInfo:
    """ffprobe で動画・音声の情報を取得する。"""
    data = _ffprobe_json(path)
    info = MediaInfo(
        path=path,
        duration=_to_float((data.get("format") or {}).get("duration")),
    )
    for stream in data.get("streams") or []:
        codec = stream.get("codec_type")
        if codec == "video" and not info.has_video:
            _apply_video(info, stream)
        elif codec == "audio":
            _apply_audio(info, stream)
    return info


def _ffmpeg_pcm_command(path: Path, sample_rate: int) -> list[str]:
    return [
        _which("ffmpeg"),
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-sn",
        "-dn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]


def decode_audio(
    path: Path,
    *,
    sample_rate: int = SAMPLE_RATE,
    duration: float | None = None,
) -> np.ndarray:
    """音声を 16kHz モノラル float32 でデコードする。

    メモリについて:
      ffmpeg の出力を ``capture_output`` で一括取得すると,
      バイト列と numpy 配列が同時に存在してピークが約2倍になる。
      ここでは ``duration`` から必要サンプル数を事前確保して
      ストリーミングで書き込み, 余計なコピーを作らない。

      16kHz/mono/float32 は 1時間あたり約 230MB。
    """
    import numpy as np

    expected = int(max(0.0, duration or 0.0) * sample_rate)
    # 余裕をみて確保 (足りなければ伸ばす)
    capacity = expected + sample_rate if expected else 0
    buf = np.empty(capacity, dtype=np.float32) if capacity else np.empty(0, dtype=np.float32)
    filled = 0
    carry = b""

    # stderr はパイプではなく一時ファイルへ逃がす (パイプ詰まりによるデッドロック回避)
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            _ffmpeg_pcm_command(path, sample_rate),
            stdout=subprocess.PIPE,
            stderr=err,
        )
        if proc.stdout is None:  # パイプ生成に失敗した場合
            proc.kill()
            raise RuntimeError(f"ffmpeg の出力を開けませんでした: {path}")
        try:
            while True:
                chunk = proc.stdout.read(1 << 20)
                if not chunk:
                    break
                data = carry + chunk
                usable = (len(data) // 4) * 4
                carry = data[usable:]
                if not usable:
                    continue
                part = np.frombuffer(data[:usable], dtype=np.float32)
                need = filled + part.size
                if need > buf.size:
                    grown = np.empty(
                        max(need, max(buf.size * 2, 1 << 20)), dtype=np.float32
                    )
                    grown[:filled] = buf[:filled]
                    buf = grown
                buf[filled:need] = part
                filled = need
        finally:
            proc.stdout.close()
            code = proc.wait()

        if code != 0:
            err.seek(0)
            detail = err.read().decode("utf-8", "replace")[:500]
            raise RuntimeError(
                f"音声を抽出できませんでした: {path}\n{detail}"
            )

    if filled == 0:
        raise RuntimeError(f"音声トラックが空です: {path}")
    return buf[:filled]


def extract_audio_wav(path: Path, out_dir: Path | None = None) -> Path:
    """16kHz モノラル WAV に変換して一時ファイルのパスを返す。"""
    ffmpeg = _which("ffmpeg")
    target_dir = out_dir or Path(tempfile.mkdtemp(prefix="jimaku-audio-"))
    target_dir.mkdir(parents=True, exist_ok=True)
    out = target_dir / (path.stem[:60] + ".16k.wav")
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(out),
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    return out
