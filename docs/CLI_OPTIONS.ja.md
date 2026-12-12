# Haru-Strata 詳細コマンドラインオプション・環境変数リファレンス

[English](CLI_OPTIONS.md) | 日本語 · [README に戻る](../README.ja.md) · [実機検証済み構成一覧](TESTED_CONFIGS.ja.md)

`scripts/run_haru_webui.py`（公式 React WebUI）、`strata-haru`（オフライン CLI）、`scripts/apply_and_build.sh`（ビルドスクリプト）、および WebUI 画面内の詳細設定に関する完全リファレンスです。

すべてのコマンドは `--help`（`-h`）に対応しており、`run_haru_webui.py --help` は追加 Python パッケージ未導入の状態でも表示できます。

---

## 1. WebUI 起動スクリプト（`scripts/run_haru_webui.py`）

### モデル・パス指定

| オプション | 既定値 | 対応環境変数 | 説明 |
| :--- | :--- | :--- | :--- |
| `--model-dir DIR` | *(必須)* | `HARU_MODEL_DIR` | `config.json`、`codec.safetensors`、`tokenizer.json`、`<quant>/` を含むディレクトリ。 |
| `--quant NAME` | `NVFP4` | — | `--model-dir` 配下の量子化ディレクトリ名。**本リリースの公式サポート対象は `NVFP4` のみです。** |
| `--lib PATH` | 自動（`./Strata/build/libstrata_haru_standalone.so`） | `STRATA_HARU_LIB` | `libstrata_haru_standalone.so` のパス。 |
| `--haru-pkg DIR` | `""` | `HARU_PKG_DIR` | 公式 `higurashi-ai/Haru` の Python パッケージルート（例: `./Haru/haru`、`sys.path` に追加）。 |

### Strata エンジン（CUDA / マルチ GPU / CPU オフロード）

| オプション | 既定値 | 対応環境変数 | 説明 |
| :--- | :--- | :--- | :--- |
| `--device N` | `0`（CLI は `-1`） | — | メイン CUDA GPU 番号（`-1` で最も空き VRAM の多い GPU を自動選択）。音声モジュール、LM 密行列、KV/GDN キャッシュ、および先頭の MoE 層を配置。 |
| `--peer N` | `-1`（CLI は `-2`） | — | サブ CUDA GPU 番号（2GPU 層分割用）。`-1` で単一 GPU、`-2` で 2 枚目を自動選択（P2P 優先・非 P2P 環境ではホスト経由 `cudaMemcpyPeerAsync` へ自動フォールバック）、`>=0` で明示指定。 |
| `--threads N` | `0`（自動） | — | ホスト常駐 MoE 層の CPU ワーカースレッド数。`0` は物理コア数 − 1 を自動選択。4 コア CPU では WebSocket/Opus I/O 用に 1 コア空けるため `--threads 3` の明示指定を推奨。 |
| `--context N` | `32768` | — | コンテキスト長（フレーム数、**7.5 Hz = 133.33 ms/frame**）。`32768` で **約 72 分**（FP16 KV `768 MiB` / INT8 KV `396 MiB`）。最小 `64`。 |
| `--kv {fp16,int8}` | `fp16` | `STRATA_HARU_KV_Q8` | Attention KV キャッシュ形式。`int8` は 64 要素ごとに FP16 スケールを持つ対称 INT8 量子化で KV VRAM を約半分に削減（わずかな丸め誤差が入る）。 |
| `--dense-q8 [off\|all\|safe\|shexp\|q5]` | `off` | `STRATA_Q36_DENSE_Q8` | LM の密行列をロード時に量子化（`--dense-q8` 単独指定で `all`）。`all`（Q8_0）は **約 4.0 GiB 節約**（`8.51 → 4.52 GiB`、完全無劣化）、`q5`（Q5_0）はさらに約 1.3 GiB 節約し 16 GB GPU で +1 MoE 層を載せつつ日本語品質を維持。 |
| `--dense-q5` | off | `STRATA_Q36_DENSE_Q8=q5` | `--dense-q8 q5` の短縮指定（Q5_0 密行列量子化、1× 16 GB RX 9060 XT + 60 GiB RAM 構成に推奨）。 |
| `--lazy-embed` / `--no-lazy-embed` | 自動（1GPU 時は ON） | `STRATA_HARU_LAZY_EMBED` | トークン埋め込みテーブル（`1.42 GiB` FP16）を無名 RAM に常駐させず GGUF から都度読み込む（ビット一致）。1GPU 構成ではホストのページキャッシュ余白を確保するため自動有効化。 |
| `--lm-head-int8` / `--no-lm-head-int8` | ON（WebUI） / OFF（CLI） | — | 行単位 INT8 `lm_head`（制御トークン行は FP32 で高精度維持）。**約 0.71 GiB VRAM 節約**。12〜32 GB GPU では ON 推奨。 |
| `--host-topk N` | `0`（WebUI） / `8`（CLI） | `STRATA_HOST_TOPK` | ホスト常駐 MoE 層のアクティブエキスパート数（WebUI は `0..8` で `0` = 全 8 個、`strata-haru` CLI は `1..8`）。Prefill と末尾 4 層は常に `K=8` を維持。`6` にするとホストメモリ帯域消費を約 22.5% 削減。 |
| `--reserve-gib G` | `0.5` | — | ランタイム用ワークスペースとしてメイン／サブ GPU に残す空き VRAM（GiB）。 |
| `--max-vram G` | 自動（空き全量） | `STRATA_HARU_MAX_VRAM_GIB` | メイン GPU で使用する合計 VRAM の上限（GiB）。他アプリとの GPU 共有や VRAM 上限テストに便利。 |
| `--peer-max-vram G` | 自動（空き全量） | `STRATA_HARU_PEER_MAX_VRAM_GIB` | サブ GPU で使用する合計 VRAM の上限（GiB）。 |
| `--gpu-layers N` | 自動 | `STRATA_HARU_GPU_LAYERS` | GPU 側（合計）に載せる MoE 層数の上限。残りはホスト RAM アリーナに配置。 |
| `--host-mmap {off,on}` | `off`（RAM アリーナ） | `STRATA_HOST_MMAP` | ホスト層エキスパートの格納方式。**既定は常に `off`（RAM アリーナ強制）** で、SSD 経由の direct-mmap ストリーミングは自動有効化しません（ページキャッシュ溢れで NVMe スラッシングが起きるため）。空き RAM の余裕が 4 GiB 未満なら安全のため起動を拒否します。 |
| `--allow-oom` | off | `STRATA_ALLOW_OOM=1` | **危険フラグ**: 起動前の 4 GiB RAM 余剰チェックを無視して強制起動します（OS の OOM-killer や激しいスワップが発生するリスクあり）。 |
| `--stream-prefill {auto,on,off}` | `auto` | `STRATA_HARU_MAIN_STREAM_PF` | 単一 GPU 向けダブルバッファ・ストリーミング prefill（約 170 MiB VRAM ステージング）。`auto` は RAM アリーナかつ `T >= 256` で自動 ON、`on` は `T >= 32` から強制 ON、`off` は CPU スパース prefill。 |

### サンプリング既定値（WebUI の「⚙ 詳細設定」からもブラウザ別に変更可能）

| オプション | 既定値 | 範囲 | 説明 |
| :--- | :--- | :--- | :--- |
| `--temperature N` | `0.7` | `>= 0` | テキストサンプリング温度（`0` で最尤トークンを選択）。 |
| `--top-k N` | `25` | `0..2147483647` | 1 フレームあたりの候補トークン上限（`0` で全候補）。 |
| `--top-p N` | `1.0` | `(0, 1]` | Nucleus サンプリングの累積確率しきい値。 |
| `--seed N` | ランダム | `0..2^63-1` | 再現性を持たせる固定シード値。 |
| `--eop-bias N` | `0` | `-5..5` | 話し始めやすさ（EOP トークンロジットへの加算値）。正で沈黙時に自発発話しやすく、負で待ちやすくなる。 |

### サーバ・通信・バッファ設定

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `--host ADDR` | `127.0.0.1` | バインドアドレス（外部待ち受け時は `0.0.0.0`）。 |
| `--port N` | `8998` | HTTP / WebSocket ポート番号。 |
| `--language CODE` | `ja` | 初回訪問時に事前選択される UI 言語（`ja`, `en`, `zh`, `ko`, `es`, `fr`, `de`, `pt`, `ru`）。 |
| `--time-limit SEC` | `7200` | 1 通話の最大時間（秒）。 |
| `--network-profile {internet,local}` | `internet` | ブラウザ↔サーバ間のバッファプロファイル。**Tailscale / スマホ / 遠隔接続では必ず `internet`**（再生開始 267 ms / 2 フレーム送信、音切れ防止）を使用。同一 PC `localhost` / 低ジッタ LAN のみ `local`（133 ms / 1 フレーム）を使用。 |
| `--webrtc {auto,on,off}` | `auto` | WebRTC Opus 通信（`aiortc` + `av` が必要）。`auto` は TURN 設定時のみ有効、`on` は LAN/localhost 向け、`off` は WebSocket 専用。 |
| `--ice-servers-file PATH` | `None` | WebRTC 用 `RTCIceServer` JSON ファイル。 |
| `--playout-start-ms MS` | プロファイル準拠 | ブラウザ再生開始バッファの上書き（ms、例: `200`）。 |
| `--catchup-target-ms MS` | プロファイル準拠 | ブラウザ追いつきターゲットの上書き（ms、例: `150`）。 |

---

## 2. ブラウザ画面上の設定（**⚙ 詳細設定**）

**ホーム画面の右上**に表示されます（会話画面に入ると自動で非表示になります）。設定値はブラウザ単位の `HttpOnly` / `SameSite=Lax` Cookie に保存されます。

- **Temperature / Top-k / Top-p / Seed / 話し始めやすさ（`eop_bias`）** — 次に開始する会話から反映。
- **接続プロファイル（`internet` / `local` / サーバ起動時設定）** — サーバを再起動せずブラウザ側の WebSocket 再生バッファ（`playout_start_ms` / `catchup_target_ms` / `mic_frames_per_page`）を切替（保存後ページ再読み込みで反映。WebRTC のサーバ側ジッタバッファは起動時の `--network-profile` を維持）。
- **会話の録画・録音（`音声＋動画` / `音声のみ` / `オフ`）** — 長時間会話でのブラウザ CPU/RAM 負荷を抑えたいときに切替（ホーム画面の参照音声録音には影響しません）。
- **CFG scale（`guidance_scale`、`1.0`〜`2.0`、既定 `1.5`）** — ホーム画面本体から再起動なしで調整可能。

---

## 3. オフライン CLI（`./Strata/build/strata-haru`）

上記のエンジン系フラグすべて（`--model-dir`, `--quant`, `--device`, `--peer`, `--threads`, `--context`, `--kv`, `--dense-q8`, `--lm-head-int8`, `--no-lm-head-int8`, `--host-topk`, `--reserve-gib`, `--max-vram`, `--peer-max-vram`, `--gpu-layers`, `--host-mmap`, `--allow-oom`, `--stream-prefill`）に加え、以下の入出力オプションが使えます。

| オプション | 既定値 | 説明 |
| :--- | :--- | :--- |
| `--system-prompt TEXT` | `""` | キャラ設定・システムプロンプト。 |
| `--user-wav PATH` | `""` | ユーザー側入力 WAV（24 kHz モノラルへ自動リサンプル）。 |
| `--ref-wav PATH` | `""` | 参照音声 WAV（3〜180 秒）。 |
| `--out-wav PATH` | `""` | モデル返答音声の出力 WAV パス。 |
| `--frames N` | `--user-wav` 準拠または `30` | 実行するフレーム数（1 フレーム = 133.33 ms）。 |
| `--speak-first` | off | モデルから先に話し始める。 |
| `--batch N` | `0`（自動） | プロンプト prefill のチャンクサイズ（`0` で 2GPU 時 `256`、1GPU 時 `64` を自動選択）。 |
| `--seed N` | `42` | 乱数シード。 |

終了コードは Strata 標準に準拠（`0`: 正常 / `--help`、`1`: 実行エラー、`2`: 引数エラー）。

---

## 4. ビルドスクリプト（`./scripts/apply_and_build.sh`）

| 環境変数・引数 | 既定値 | 説明 |
| :--- | :--- | :--- |
| `STRATA_DIR`（第 1 引数） | `./Strata` | 上流 Strata のチェックアウト先ディレクトリ。 |
| `HARU_BACKEND` | `auto` | GPU バックエンド選択：`auto`、`cuda`、または `hip`（AMD ROCm）。 |
| `ROCM_PATH` | 自動解決 | `hip` ビルド時の ROCm インストールパス（例: `/opt/rocm`）。 |
| `HIP_ARCHS` | `rocminfo` 自動検出 | `;` 区切りの AMD GPU ターゲット指定（例: `gfx1200`）。非互換 iGPU（例: `gfx1036`）は自動除外。 |
| `CUDACXX` | 自動解決 | `nvcc` のパス指定（V100 `sm_70` では `/usr/local/cuda-12.9/bin/nvcc` を指定）。 |
| `CUDA_ARCHS` | `nvidia-smi` 自動検出 | `;` 区切りの SM 指定（例: `70`, `86`, `89`, `70;89`, `120`）。 |
| `JOBS` | `nproc` | 並列ビルド数。 |
| `HARU_FORCE_REAPPLY=1` | `0` | 既存チェックアウトを `git reset --hard` で初期化してパッチ再適用（`build/` は保持して高速再ビルド）。 |

---

## 5. その他の環境変数

| 環境変数 | 既定値 | 説明 |
| :--- | :--- | :--- |
| `HARU_NO_PROMPT_CACHE=1` | `0` | プロンプト KV/GDN スナップショットキャッシュを無効化（RAM を最大 約 1.5〜2 GiB 節約）。 |
| `STRATA_HARU_STREAM_PF=0/1` | auto | 2GPU ピア側ストリーミング prefill（サブ GPU の空き VRAM >= 1.8 GiB で自動 ON）。 |
| `STRATA_NO_PEER_LM_HEAD=1` | `0` | 2GPU P2P 時の GPU 1 への INT8 `TextIOHead`（`lm_head`）オフロードを無効化。 |
| `STRATA_ZC_HOST_PKT=1` | `0` | ゼロコピー固定ホストパケット転送を有効化（RDNA4 での非コヒーレント `atomicAdd` ハング防止のため既定無効）。 |

---

## 6. 構成別おすすめ起動コマンド例

```bash
# 1) 1GPU 24-32 GB + 64 GB RAM（同一 PC localhost）
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
  --device 0 --peer -1 --lm-head-int8 --network-profile local --webrtc off

# 2) Tailscale / リモート / スマホ経由（4 コア CPU の例）
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
  --device 0 --peer -1 --threads 3 --lm-head-int8 --network-profile internet --webrtc off

# 3) 2GPU（24 GB × 2 / 24 GB + 16 GB / 32 GB × 2）
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
  --device 0 --peer 1 --lm-head-int8 --network-profile internet --webrtc off

# 4) 2GPU 12 GB + 12 GB（例: RTX 3060 / 4070 × 2）+ 64 GB RAM
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
  --device 0 --peer 1 --dense-q8 --kv int8 --lm-head-int8 \
  --network-profile internet --webrtc off

# 5) AMD ROCm/HIP 2GPU 16 GB + 16 GB（例: RX 9060 XT 16GB × 2）+ 60 GB DDR5
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
  --device 0 --peer 1 --dense-q8 all --kv int8 --lm-head-int8 --host-mmap on \
  --reserve-gib 0.5 --threads 6 --network-profile local --webrtc off

# 6) AMD ROCm/HIP 1GPU 16 GB（例: RX 9060 XT 16GB × 1）+ 60 GB DDR5（スワップ 0）
python3 scripts/run_haru_webui.py \
  --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
  --device 0 --peer -1 --dense-q5 --kv int8 --lm-head-int8 \
  --reserve-gib 0.5 --context 8192 --threads 6 --network-profile local --webrtc off
```
