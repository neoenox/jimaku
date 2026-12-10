"""コマンドラインインターフェース。"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
from pathlib import Path

from . import __version__
from .asr import DEFAULT_MODEL, MODEL_PRESETS, cuda_available, pick_device
from .audio import AUDIO_SUFFIXES, VIDEO_SUFFIXES, has_ffmpeg, probe
from .cue import CueOptions
from .pipeline import RunOptions, run_video
from .subtitle import STYLE_PRESETS, SubtitleStyle

logger = logging.getLogger("jimaku")

SUPPORTED_SUFFIXES = VIDEO_SUFFIXES | AUDIO_SUFFIXES


# --- 端末表示 -------------------------------------------------------------


def _supports_color() -> bool:
    return sys.stdout.isatty()


def _c(text: str, code: str) -> str:
    if not _supports_color():
        return text
    return f"\033[{code}m{text}\033[0m"


def _fmt_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


class _ProgressPrinter:
    """tqdm 無しの軽量プログレス表示。"""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and sys.stderr.isatty()
        self._last = -1.0
        self._start = time.perf_counter()
        self._width = 28

    def __call__(self, frac: float, msg: str) -> None:
        if not self.enabled:
            return
        # 50ms 間隔 or 大きな変化のときだけ描画
        now = time.perf_counter()
        if frac < 1.0 and now - self._last < 0.05:
            return
        self._last = now
        frac = min(1.0, max(0.0, frac))
        filled = int(self._width * frac)
        bar = "█" * filled + "░" * (self._width - filled)
        elapsed = now - self._start
        sys.stderr.write(
            f"\r  {bar} {frac * 100:5.1f}%  {msg[:28]:<28} {elapsed:5.1f}s"
        )
        sys.stderr.flush()

    def close(self) -> None:
        if self.enabled:
            sys.stderr.write("\r" + " " * 96 + "\r")
            sys.stderr.flush()
        elif self._last >= 0:
            sys.stderr.write("\n")


# --- 共通オプション -------------------------------------------------------


def _add_common(sp: argparse.ArgumentParser) -> None:
    g = sp.add_argument_group("認識エンジン")
    g.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL,
        help=f"Whisper モデル ({', '.join(sorted(MODEL_PRESETS))} または HuggingFace ID)",
    )
    g.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="実行デバイス (既定: auto)",
    )
    g.add_argument("--compute-type", default=None, help="ctranslate2 の量子化 (float16/int8/...)")
    g.add_argument(
        "-l",
        "--language",
        default="ja",
        help="音声の言語 (既定: ja。'auto' で自動判定)",
    )
    g.add_argument(
        "--task",
        choices=("transcribe", "translate"),
        default="transcribe",
        help="translate で英語字幕に翻訳",
    )
    g.add_argument("--no-vad", action="store_true", help="無音検出 (VAD) を無効化")
    g.add_argument("--initial-prompt", default=None, help="認識を誘導するヒント文")

    g = sp.add_argument_group("字幕の見た目")
    g.add_argument("--max-line-width", type=float, default=16.0, help="1行の最大幅 (全角換算, 既定16)")
    g.add_argument("--max-lines", type=int, default=2, help="1字幕の最大行数 (既定2)")
    g.add_argument("--max-cue-width", type=float, default=28.0, help="1字幕の最大幅 (既定28)")
    g.add_argument("--font", default=None, help="フォント名 (焼き込み時)")
    g.add_argument("--font-scale", type=float, default=None, help="フォントサイズ比率 (既定 0.052)")
    g.add_argument(
        "--style",
        choices=sorted(STYLE_PRESETS),
        default="standard",
        help="焼き込みスタイルのプリセット",
    )

    g = sp.add_argument_group("タイミング")
    g.add_argument("--min-duration", type=float, default=1.0, help="最短表示秒 (既定1.0)")
    g.add_argument("--max-duration", type=float, default=7.0, help="最長表示秒 (既定7.0)")
    g.add_argument("--max-cps", type=float, default=14.0, help="最大読み速度 全角字/秒 (既定14)")
    g.add_argument("--lead-in", type=float, default=0.0, help="表示を発話より早める秒数 (既定0)")
    g.add_argument("--tail", type=float, default=0.2, help="発話後に残す秒数 (既定0.2)")
    g.add_argument("--sentence-gap", type=float, default=0.55, help="文を切る無音秒 (既定0.55)")
    g.add_argument("--comma-gap", type=float, default=0.28, help="読点後に切る無音秒 (既定0.28)")

    g = sp.add_argument_group("出力")
    g.add_argument("-f", "--format", default="srt,vtt,txt", help="字幕形式 (カンマ区切り)")
    g.add_argument("--burn", action="store_true", help="動画に字幕を焼き込む")
    g.add_argument("--softsub", action="store_true", help="字幕トラックとして埋め込む")
    g.add_argument("-o", "--outdir", default=None, help="出力先ディレクトリ")
    g.add_argument("--suffix", default="", help="出力ファイル名に付ける接尾辞")
    g.add_argument("--crf", type=int, default=18, help="焼き込み時の画質 (小さいほど高画質)")
    g.add_argument("--preset", default="medium", help="x264 プリセット")
    g.add_argument("--dump-json", action="store_true", help="単語タイムスタンプ込みの JSON も出力")
    g.add_argument(
        "--no-overwrite", action="store_true", help="既存の字幕ファイルを上書きしない"
    )
    g.add_argument("-q", "--quiet", action="store_true", help="進捗表示を抑制")


def _cue_options(args: argparse.Namespace) -> CueOptions:
    return CueOptions(
        max_line_width=args.max_line_width,
        max_lines=args.max_lines,
        max_cue_width=args.max_cue_width,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        max_cps=args.max_cps,
        lead_in=args.lead_in,
        tail=args.tail,
        sentence_gap=args.sentence_gap,
        comma_gap=args.comma_gap,
    ).normalized()


def _style(args: argparse.Namespace) -> SubtitleStyle:
    base = STYLE_PRESETS[args.style]
    if args.font or args.font_scale:
        from dataclasses import replace

        base = replace(
            base,
            font=args.font or base.font,
            size_ratio=args.font_scale or base.size_ratio,
        )
    return base


def _collect_inputs(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            files.extend(
                sorted(
                    q
                    for q in path.iterdir()
                    if q.is_file() and q.suffix.lower() in SUPPORTED_SUFFIXES
                )
            )
        elif path.is_file():
            files.append(path)
        else:
            # glob 展開
            matches = sorted(Path().glob(p)) if any(c in p for c in "*?[") else []
            if matches:
                files.extend(m for m in matches if m.is_file())
            else:
                logger.warning("見つかりません: %s", p)
    seen: set[Path] = set()
    out: list[Path] = []
    for f in files:
        r = f.resolve()
        if r not in seen:
            seen.add(r)
            out.append(f)
    return out


# --- サブコマンド ---------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    inputs = _collect_inputs(args.src)
    if not inputs:
        print("入力ファイルがありません。", file=sys.stderr)
        return 2

    formats = [f.strip().lower().lstrip(".") for f in args.format.split(",") if f.strip()]
    if not formats:
        formats = ["srt"]

    opts = RunOptions(
        model=args.model,
        device=args.device,
        compute_type=args.compute_type,
        language=None if args.language == "auto" else args.language,
        task=args.task,
        vad=not args.no_vad,
        initial_prompt=args.initial_prompt,
        cue=_cue_options(args),
        formats=formats,
        burn=args.burn,
        softsub=args.softsub,
        style=_style(args),
        crf=args.crf,
        preset=args.preset,
        outdir=Path(args.outdir) if args.outdir else None,
        suffix=args.suffix,
        dump_json=args.dump_json,
        overwrite=not args.no_overwrite,
    )

    total = len(inputs)
    failures = 0
    for i, src in enumerate(inputs, 1):
        print()
        print(_c(f"[{i}/{total}] {src.name}", "1;36"))
        printer = _ProgressPrinter(enabled=not args.quiet)
        try:
            result = run_video(src, opts, progress=printer)
        except Exception as exc:
            printer.close()
            failures += 1
            print(_c(f"  失敗: {exc}", "31"))
            if args.verbose:
                logger.exception("詳細")
            continue
        finally:
            printer.close()

        media = result.media
        res_line = (
            f"  {result.cue_count}字幕 / {result.chars}文字 / "
            f"平均{result.cps:.1f}字毎秒"
        )
        if media and media.duration:
            res_line += f" / {_fmt_time(media.duration)} の音声を {result.elapsed:.1f}s で処理"
        print(_c(res_line, "32"))
        issues = getattr(result, "issues", {}) or {}
        if issues.get("too_short") or issues.get("too_fast"):
            print(
                _c(
                    f"  注意: 発話が速く/短く、制約を満たせない字幕が "
                    f"{issues.get('too_short', 0)} 枚 (短すぎ) / "
                    f"{issues.get('too_fast', 0)} 枚 (速すぎ) あります。"
                    " --max-cps や --min-duration を緩めるか、"
                    "--max-cue-width を広げてください。",
                    "33",
                )
            )
        for kind, path in result.files.items():
            print(f"  → {path}  ({kind})")

        _print_preview(result.cues)

    print()
    if failures:
        print(_c(f"{failures}/{total} 件が失敗しました。", "31"), file=sys.stderr)
        return 1
    print(_c(f"完了: {total} 件", "1;32"))
    return 0


def _print_preview(cues, limit: int = 6) -> None:
    if not cues:
        return
    print()
    print(_c("  プレビュー", "2"))
    for cue in cues[:limit]:
        stamp = f"{_fmt_time(cue.start):>6} → {_fmt_time(cue.end):<6}"
        first = cue.lines[0] if cue.lines else ""
        print(f"    {stamp} {first}")
        for extra in cue.lines[1:]:
            print(f"    {'':>14} {extra}")
    if len(cues) > limit:
        print(f"    ... 他 {len(cues) - limit} 字幕")


def cmd_probe(args: argparse.Namespace) -> int:
    for p in _collect_inputs(args.src):
        info = probe(p)
        print(f"\n{p}")
        print(f"  長さ     : {_fmt_time(info.duration)} ({info.duration:.2f}s)")
        print(f"  映像     : {info.display_width}x{info.display_height} @ {info.fps:.3g}fps"
              if info.has_video else "  映像     : なし")
        print(f"  音声     : {'あり' if info.has_audio else 'なし'}")
        if info.rotation:
            print(f"  回転     : {info.rotation}度")
    return 0


def cmd_models(_: argparse.Namespace) -> int:
    device, compute = pick_device("auto")
    print(f"デバイス: {device} / {compute}  (CUDA: {'利用可' if cuda_available() else '不可'})")
    print("\nモデルプリセット:")
    for key, value in MODEL_PRESETS.items():
        mark = " (既定)" if value == DEFAULT_MODEL else ""
        print(f"  {key:<10} → {value}{mark}")
    print("\nスタイルプリセット:")
    for name in STYLE_PRESETS:
        print(f"  {name}")
    return 0


def cmd_doctor(_: argparse.Namespace) -> int:
    ok = True
    print("環境チェック")
    print(f"  Python           : {sys.version.split()[0]}")
    print(f"  ffmpeg           : {'OK' if has_ffmpeg() else '見つかりません'}")
    ok &= has_ffmpeg()

    try:
        from sudachipy import dictionary

        dic = dictionary.Dictionary(dict_type="core")
        n = len(list(dic.create().tokenize("動作確認です。")))
        print(f"  SudachiPy        : OK ({n}形態素)")
    except Exception as exc:  # noqa: BLE001
        print(f"  SudachiPy        : 不可 ({exc}) → 近似改行で動作します")

    try:
        import ctranslate2

        count = ctranslate2.get_cuda_device_count()
        print(f"  ctranslate2      : {ctranslate2.__version__} / CUDA デバイス {count}")
        if count == 0:
            print("  GPU              : 利用不可 (CPU int8 で動作します)")
    except Exception as exc:  # noqa: BLE001
        print(f"  ctranslate2      : 不可 ({exc})")
        ok = False

    device, compute = pick_device("auto")
    print(f"  既定の実行環境   : {device} / {compute}")
    model_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if model_cache.exists():
        total = sum(f.stat().st_size for f in model_cache.rglob("*") if f.is_file())
        print(f"  モデルキャッシュ : {model_cache} ({total / 1e9:.1f} GB)")
    free = shutil.disk_usage(Path.cwd()).free
    print(f"  空き容量         : {free / 1e9:.1f} GB")
    return 0 if ok else 1


LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def cmd_serve(args: argparse.Namespace) -> int:
    import secrets

    import uvicorn

    from .server import create_app

    token = args.token
    if args.host not in LOOPBACK:
        # 外部公開はトークン必須。無ければ生成して表示する（無認証公開はさせない）
        if not token:
            token = secrets.token_urlsafe(24)
            print(
                _c("外部公開のためアクセストークンを自動生成しました:", "33"),
                file=sys.stderr,
            )
            print(f"  token: {token}", file=sys.stderr)
            print(
                f"  URL  : http://<このPCのIP>:{args.port}/?token={token}",
                file=sys.stderr,
            )
        print(
            _c(
                "警告: LAN に公開しています。信頼できるネットワークでのみ使用してください。",
                "33",
            ),
            file=sys.stderr,
        )

    app = create_app(
        default_model=args.model,
        outdir=Path(args.outdir) if args.outdir else Path.cwd() / "outputs",
        default_language=None if args.language == "auto" else args.language,
        burn=args.burn,
        device=args.device,
        token=token,
        max_upload_bytes=int(args.max_upload_mb * 1024 * 1024),
        max_queue=args.max_queue,
        keep_jobs=args.keep_jobs,
        ttl_hours=args.ttl_hours,
        extra_hosts=[args.host, *args.allow_host],
    )
    base = f"http://{args.host}:{args.port}"
    url = f"{base}/?token={token}" if token else base
    print(_c(f"jimaku Web UI: {url}", "1;36"))
    if args.open:
        import webbrowser

        webbrowser.open(url)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


# --- エントリポイント -----------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jimaku",
        description="動画に自動で字幕をつける (faster-whisper + 文節改行)",
    )
    parser.add_argument("--version", action="version", version=f"jimaku {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="詳細ログを表示")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="動画から字幕を生成する")
    p_run.add_argument("src", nargs="+", help="動画/音声ファイル, ディレクトリ, glob")
    _add_common(p_run)
    p_run.set_defaults(func=cmd_run)

    p_probe = sub.add_parser("probe", help="メディア情報を表示する")
    p_probe.add_argument("src", nargs="+")
    p_probe.set_defaults(func=cmd_probe)

    p_models = sub.add_parser("models", help="利用可能なモデル/スタイルを表示する")
    p_models.set_defaults(func=cmd_models)

    p_doctor = sub.add_parser("doctor", help="動作環境を確認する")
    p_doctor.set_defaults(func=cmd_doctor)

    p_serve = sub.add_parser("serve", help="ローカル Web UI を起動する")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--open", action="store_true", help="ブラウザを自動で開く")
    p_serve.add_argument("-m", "--model", default=DEFAULT_MODEL)
    p_serve.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p_serve.add_argument("-l", "--language", default="ja")
    p_serve.add_argument("-o", "--outdir", default=None)
    p_serve.add_argument("--burn", action="store_true", help="既定で焼き込みも行う")
    g = p_serve.add_argument_group("セキュリティ / 制限")
    g.add_argument(
        "--token",
        default=None,
        help="アクセストークン (ループバック以外で公開する場合は必須。未指定なら自動生成)",
    )
    g.add_argument(
        "--allow-host",
        action="append",
        default=[],
        metavar="HOST",
        help="Host ヘッダ検証で追加許可するホスト名 (例: jimaku.example.com)",
    )
    g.add_argument("--max-upload-mb", type=int, default=4096, help="1ファイルの上限 (MB)")
    g.add_argument("--max-queue", type=int, default=8, help="待機ジョブの上限")
    g.add_argument("--keep-jobs", type=int, default=20, help="保持する完了ジョブ数")
    g.add_argument("--ttl-hours", type=float, default=24.0, help="完了ジョブの保持時間")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    try:
        return int(args.func(args) or 0)
    except KeyboardInterrupt:
        print("\n中断しました。", file=sys.stderr)
        return 130


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
