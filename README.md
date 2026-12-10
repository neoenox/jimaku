# jimaku — 動画に自動で字幕をつける

`jimaku`（字幕）は、動画の音声を **完全ローカル** で文字起こしして字幕ファイルを作るツールです。
faster-whisper で認識し、**日本語の文節単位で改行**し、**発話より先に字幕が出ないようにタイミングを補正**します。

```
動画 ─▶ 音声抽出 ─▶ Whisper 認識(単語時刻つき) ─▶ キュー分割 ─▶ 文節改行 ─▶ タイミング補正 ─▶ SRT/VTT/TXT/ASS
                                                                                    └─▶ 焼き込み動画
```

## 特徴

| | |
|---|---|
| **オフライン** | API キー不要。音声は外部に送信しません。 |
| **GPU 対応** | NVIDIA GPU があれば自動で CUDA を使用（無ければ CPU int8）。 |
| **自然な改行** | SudachiPy で形態素解析し、**文節境界**でのみ折り返します。「文字数で切る」ことはしません。 |
| **前出ししない** | Whisper の**単語タイムスタンプ**からキューを組み立てるので、「まだ喋っていない言葉」が先に出ません。 |
| **読みやすさ調整** | 最短表示時間・最大読み速度・最大行数・1行の幅を指定できます。 |
| **焼き込み** | ffmpeg + libass で、スタイル付きの字幕入り動画をそのまま出力。 |
| **CLI と Web UI** | コマンド1発でも、ブラウザにドラッグ&ドロップでも。 |

## 必要なもの

- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- **FFmpeg**（`ffmpeg` と `ffprobe` が PATH にあること）
- 推奨: NVIDIA GPU（8GB 以上あると `large-v3` が快適）

## インストール

```bash
git clone https://github.com/neoenox/jimaku.git && cd jimaku
uv sync
uv run jimaku doctor          # 環境チェック
```

`uv run` を毎回付けたくなければ:

```bash
uv tool install --editable .
jimaku doctor
```

## クイックスタート

### コマンドライン

```bash
# 字幕ファイルだけ作る（動画の隣に .srt / .vtt / .txt）
uv run jimaku run video.mp4

# 字幕を焼き込んだ動画も同時に作る
uv run jimaku run video.mp4 --burn

# フォルダ内の動画をまとめて処理
uv run jimaku run ./videos -o ./outputs --burn

# モデルを変える（速い / 高精度）
uv run jimaku run video.mp4 -m turbo
uv run jimaku run video.mp4 -m large-v3
```

### Web UI

```bash
uv run jimaku serve --open
```

`http://127.0.0.1:8765` が開きます。動画をドラッグ&ドロップすると、
進捗が表示され、完了後に SRT / VTT / TXT と焼き込み動画をダウンロードできます。

## 出力ファイル

`video.mp4` に対して:

| ファイル | 内容 |
|---|---|
| `video.srt` | 標準的な字幕ファイル（ほぼ全てのプレイヤー / 編集ソフト） |
| `video.vtt` | Web 用（HTML5 `<track>`） |
| `video.txt` | タイムスタンプ付きの文字起こし |
| `video.ass` | スタイル付き字幕（`--format` に `ass` を追加した場合） |
| `video.hardsub.mp4` | 字幕を焼き込んだ動画（`--burn`） |
| `video.softsub.mkv` | 字幕トラックを埋め込んだ動画（`--softsub`） |
| `video.jimaku.json` | 単語タイムスタンプ込みのデバッグ用データ（`--dump-json`） |

## 主なオプション

```
認識
  -m, --model          large-v3 (既定) / turbo / medium / small / kotoba / HF のモデルID
      --device         auto (既定) / cuda / cpu
  -l, --language       ja (既定) / auto / en / ...
      --no-vad         無音検出を無効化
      --initial-prompt 認識を誘導するヒント文（固有名詞など）

見た目
      --max-line-width 1行の最大幅（全角換算、既定 16）
      --max-lines      1字幕の最大行数（既定 2）
      --max-cue-width  1字幕の最大幅（全角換算、既定 28）
      --font           フォント名（焼き込み時、既定 "Yu Gothic UI"）
      --style          standard / bold / cinema / box

タイミング
      --min-duration   最短表示秒（既定 1.0）
      --max-duration   最長表示秒（既定 7.0）
      --max-cps        最大読み速度 全角字/秒（既定 14）
      --lead-in        表示を発話より早める秒数（既定 0：前出ししない）
      --tail           発話後に残す秒数（既定 0.2）
      --sentence-gap   文を切る無音秒（既定 0.55）
      --comma-gap      読点のあとで切る無音秒（既定 0.28）

出力
  -f, --format         srt,vtt,txt（カンマ区切り）
      --burn           字幕を焼き込む
      --softsub        字幕トラックとして埋め込む
  -o, --outdir         出力先
      --suffix         出力名の接尾辞
```

## 改行とタイミングの調整

この2点が字幕の読みやすさを決めるので、専用のパラメータを持たせています。

### 改行（文節単位）

```
× 文字数で折り返す             ○ 文節で折り返す
駅前の新しいカフェに行っ        駅前の新しいカフェに
てみたいんですよ。              行ってみたいんですよ。
```

- `--max-line-width 16` … 1行 全角16文字まで
- `--max-lines 2` … 2行まで
- 行の長さが揃うように分割位置を選び、**行頭禁則**（`、。」` などを行頭に置かない）と
  **行末禁則**（`「（` を行末に置かない）を守ります。
- `--max-cue-width` を超える文は、読点や文節の境界で複数の字幕に分かれます。

### タイミング（前出しの防止）

悪い例：発話は 12.2 秒からなのに、字幕が 8.0 秒から出ている。

jimaku は Whisper の**単語ごとの時刻**を使うため、こうはなりません。

- 字幕の表示開始 = **その字幕の最初の単語の発話開始**
- 文末記号・無音（`--sentence-gap`）・読点後のポーズ（`--comma-gap`）で必ずキューを切る
- `--lead-in 0`（既定）では絶対に早出ししない。早めに出したい場合だけ正の値を指定
- 表示終了は「発話終了 + `--tail`」。読み速度が速すぎる場合は `--max-cps` を満たすまで終端を延長
- キュー同士は絶対に重ならない

「もっと早く出したい」→ `--lead-in 0.2`
「字幕が長く残りすぎる」→ `--tail 0.1`
「1枚に長すぎる」→ `--max-cue-width 24` / `--max-duration 5`

## 仕組み

```
src/jimaku/
  audio.py     ffmpeg で 16kHz モノラルにデコード / ffprobe でメディア情報
  asr.py       faster-whisper（単語タイムスタンプ必須、VAD、モデルキャッシュ）
  cue.py       単語列 → 文分割 → キュー分割 → タイミング補正
  bunsetsu.py  SudachiPy による文節分割 + 禁則を考慮した改行
  subtitle.py  SRT / VTT / TXT / ASS の書き出し
  burn.py      ffmpeg + libass による焼き込み / 字幕トラック埋め込み
  pipeline.py  上記をつなぐ
  cli.py       コマンドライン
  server.py    ローカル Web UI（FastAPI、GPU を使うのでジョブは逐次実行）
```

タイミング補正の考え方は `cue.py` の `refine_timing()` にコメント付きで書いてあります。

## モデルの選び方

| プリセット | 実体 | サイズ | 用途 |
|---|---|---|---|
| `large-v3`（既定） | Systran/faster-whisper-large-v3 | 約3GB | 最高精度。日本語も安定 |
| `turbo` | large-v3-turbo | 約1.6GB | 2〜3倍速い。精度はやや劣る |
| `medium` / `small` | — | 0.5〜1.5GB | 非力なマシン、下書き |
| `kotoba` | kotoba-tech/kotoba-whisper-v2.0-faster | 約1.5GB | 日本語特化。句読点が付きやすい |

初回実行時はモデルのダウンロードが入ります（Hugging Face のキャッシュに保存され、2回目以降は数秒で起動）。

## 困ったとき

| 症状 | 対処 |
|---|---|
| `ffmpeg が見つかりません` | FFmpeg をインストールし PATH を通す。`jimaku doctor` で確認 |
| GPU を使わず遅い | `nvidia-smi` でドライバ確認 → `jimaku models` で `CUDA: 利用可` か確認 |
| メモリ不足で落ちる | `-m medium` か `--compute-type int8_float16` |
| 字幕がズレる | `--no-vad` を試す。BGM が大きい素材では VAD が効きすぎることがある |
| 改行が不自然 | `--max-line-width` を 13〜18 で調整。SudachiPy が無いと近似分割になる（`jimaku doctor`） |
| 認識が誤る | `--initial-prompt "固有名詞、専門用語"` で誘導 |

## 開発

```bash
uv run pytest            # テスト
uv run jimaku doctor     # 環境チェック
uv run jimaku probe x.mp4
```

テストは「前出ししないこと」「キューが重ならないこと」「禁則を破らないこと」を機械的に検証しています。
