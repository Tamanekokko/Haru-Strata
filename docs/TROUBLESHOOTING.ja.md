# トラブルシューティング＆会話チューニングガイド

[English](TROUBLESHOOTING.md) | 日本語 · [README に戻る](../README.ja.md) · [詳細フラグ解説](CLI_OPTIONS.ja.md) · [実機検証済み構成一覧](TESTED_CONFIGS.ja.md)

ビルドエラー、メモリ不足、Tailscale 経由での音切れ、モデルが黙ってしまう・発音が不明瞭なときのパラメータ調整（CFG / Temperature / 相槌 / 話し始めやすさ）、および WebUI 録画まわりの実践的な対処法をまとめています。

---

## 1. ビルド・CUDA Toolkit まわりのエラー

### `iq_kernels.cu` で `"incomplete type is not allowed"` が出る（CUDA 12.0）
- **原因**: Ubuntu 標準パッケージの `/usr/bin/nvcc`（CUDA 12.0）は上流 Strata の `iq_kernels.cu` をコンパイルできません。
- **対処**: CUDA 12.1–12.9（12.9 推奨）または CUDA 13.0+ を入れ、`CUDACXX` で指定してビルドしてください。
  ```bash
  CUDACXX=/usr/local/cuda-12.9/bin/nvcc ./scripts/apply_and_build.sh
  ```

### V100 (`sm_70`) で CUDA 13 を使うと失敗する（`Unsupported gpu architecture 'compute_70'`）
- **原因**: NVIDIA CUDA 13 では Volta (`sm_70`) のコンパイルサポートが削除されています。
- **対処**: **CUDA 12.9** を指定してビルドしてください。
  ```bash
  CUDACXX=/usr/local/cuda-12.9/bin/nvcc CUDA_ARCHS=70 ./scripts/apply_and_build.sh
  ```

### Blackwell (`sm_120`, RTX 5090 / RTX PRO 6000) で CUDA 12.x を使うと警告が出る
- **原因**: Blackwell 向け FP4 カーネル（`strata_pf_fp4`）は **CUDA 13.0+** が必須で、CUDA 12.8 には長プロンプト不安定性があります。
- **対処**: **CUDA 13.0+** を使用してください（`CUDACXX=/usr/local/cuda-13.0/bin/nvcc`）。

### 既存の `Strata/` に新しいパッチを当て直すと `[2/4]` で失敗する
- **原因**: 旧バージョンの `haru-strata.patch` が既に当たっています。
- **対処**: `HARU_FORCE_REAPPLY=1` を付けて再実行してください（`Strata/build` は保持されるため差分リビルドで速く終わります）。
  ```bash
  HARU_FORCE_REAPPLY=1 ./scripts/apply_and_build.sh
  ```

---

## 2. RAM・VRAM 不足と起動エラー

### `insufficient host RAM for RAM-resident host experts` で起動が止まる
- **原因**: Haru-Strata は既定でホスト層を必ず RAM アリーナへ常駐させ、OS 用に **4 GiB 以上** の空き余裕（`MemAvailable >= ホスト層サイズ + 4 GiB`）を要求します。SSD 参照の `direct-mmap` ストリーミングは、64 GB RAM 機でページキャッシュ溢れ（300 万回超の SSD ページフォールト）を起こし ~850 ms/frame まで失速するため自動有効化を廃止しています。
- **対処（上から順に推奨）**:
  1. ブラウザや他の LLM サーバなど RAM を大きく使うプロセスを閉じる。
  2. GPU 側の VRAM を空けて GPU 常駐層を増やす（＝ホスト RAM 消費を減らす）：
     - **`--dense-q8`** を付ける（VRAM 約 4.0 GiB 節約 → GPU に +3 層載り、**ホスト RAM を約 −3.8 GiB 削減**）。
     - **`--kv int8`** を付ける、または **`--context 16384`**（約 36 分）や **`8192`**（約 18 分）に絞る。
     - **`--lm-head-int8`** が有効か確認する（WebUI は既定 ON、CLI は明示指定が必要）。
  3. **`HARU_NO_PROMPT_CACHE=1`** でスナップショットキャッシュを無効化する（最大 約 1.5〜2 GiB 節約）。
  4. **最終手段（OOM 覚悟）**: 起動前チェックを無視して強制起動する場合は **`--allow-oom`**（`STRATA_ALLOW_OOM=1`）を付ける（OS の OOM-killer や激しいスワップのリスクあり）。

### 12 GB メイン GPU（例: RTX 3060 / 4070 × 2）で OOM する
- **原因**: 既定の FP16 密行列（`8.71 GiB`）＋音声モジュール（`2.06 GiB`）＋32K FP16 KV/エンジン領域（`~1.84 GiB`）＋CUDA コンテキストだけで GPU 0 が **`約 13.3 GiB`** 必要となり、MoE 層 0 層の時点で 12 GB を超えます。
- **対処**: **`--dense-q8`** と **`--kv int8`** を併用してください（2× 12 GB 相当で各 GPU **`10.5 GiB`**・欠落 0 ms の実機検証済み）。
  ```bash
  python3 scripts/run_haru_webui.py \
    --model-dir ./Haru-122B-A10B-Preview-GGUF --haru-pkg ./Haru/haru \
    --device 0 --peer 1 --dense-q8 --kv int8 --lm-head-int8 \
    --network-profile internet --webrtc off
  ```

### 他のアプリと GPU を共有したい
- **`--max-vram <GiB>`**、**`--peer-max-vram <GiB>`**、**`--gpu-layers <N>`** で Haru-Strata が使う VRAM / 層数に上限を掛けられます。

### `Speech onset bias (--eop-bias) requires rebuilding libstrata_haru_standalone.so`
- **原因**: ビルド済みの `libstrata_haru_standalone.so` が古く、`eop_bias` 対応シンボルが含まれていません。
- **対処**: `HARU_FORCE_REAPPLY=1 ./scripts/apply_and_build.sh` でリビルドしてください。

---

## 3. 音切れ・遅延・Tailscale / 遠隔接続

### Tailscale / スマホ / 遠隔環境で音が切れる（`missed ms` が増える）
- **原因**: `--network-profile local` は再生バッファが `133 ms`・マイク送信が 1 フレーム単位と薄いため、Tailscale 経由（`p50 ≈ 250–410 ms`）の揺らぎでバッファ枯渇します。また 4 コア CPU で全コアを CPU MoE に使うと Python の WebSocket / Opus 処理が詰まります。
- **対処**:
  1. **`--network-profile internet`**（既定値・再生開始バッファ `267 ms` / 2 フレーム送信）で起動する。
  2. 4 コア CPU の場合は **`--threads 3`** を指定し、1 コアを OS と WebSocket/Opus I/O 用に空ける。
  3. サーバを再起動しなくても、ホーム画面右上の **⚙ 詳細設定** からブラウザ別に **接続プロファイル** を `internet` へ切り替えられます（保存後にページ再読み込みで反映）。

### Tailscale / LAN で応答遅延（約 400 ms）をもう少し詰めたい
- **仕組み**: `--network-profile internet` は欠落ゼロを優先し、`267 ms` 再生バッファ＋2 フレームまとめ送信＋推論（~70 ms）で計 ~410 ms になります。
- **調整**:
  - 回線のジッタが小さければ **`--playout-start-ms 200 --catchup-target-ms 150`** のように段階的に詰めてください。
  - **同一 PC（`http://localhost:8998`）** なら **`--network-profile local --webrtc off`**（再生バッファ 133 ms）が最適です。
  - 直接 UDP が通る LAN なら `aiortc==1.15.0` と `av>=14` を入れ **`--webrtc on --network-profile local`** も使えます。

### CPU オフロードがリアルタイムに追いつかない（`RTF > 1.0` / 133 ms 超過）
1. `--host-mmap on` を使っていないか（RAM アリーナになっているか）・スワップしていないか確認する。
2. **`--dense-q8`** を付けて GPU 常駐層を +3 層増やす。
3. **`--host-topk 6`** を指定し、ホスト層のメモリ帯域消費を約 22.5% 削減する（Prefill と末尾 4 層は `K=8` のまま維持）。
4. GPU が 2 枚ある場合は **`--peer 1`** を使う（NVLink なしの PCIe Gen3 x8/x8 でも約 2 倍高速化）。

---

## 4. 会話チューニング（無言になる・割り込み・発音の明瞭さ）

### モデルが黙ってしまう／なかなか話し始めないとき
1. **「話し始めやすさ（`eop_bias`）」を少し上げる**:
   - ホーム画面右上の **⚙ 詳細設定** を開き、**話し始めやすさ** を **`+1.0` 〜 `+2.0`** 程度に上げてみてください（起動引数 `--eop-bias 1.5` でも可）。
   - ※上げすぎ（`+4`〜`+5`）ると沈黙した瞬間にすぐ喋り出したり、こちらの発言途中で割り込みやすくなるため、0.5〜1.0 刻みの微調整がおすすめです。
2. **キャラ設定の「モデルの相づち」を多めにする**:
   - ホーム画面のキャラクター設定で **モデルの相づち** を多め寄りにし、人物設定にも「テンポよく相づちを打ち、短く質問を返しながら会話を続ける」など会話向けの指示を入れると反応が活発になります。
3. **Temperature / Top-k / Top-p を調整する**:
   - **`temperature` が低すぎる（`0.0`〜`0.3`）** と慎重になりすぎて無音トークン（PAD）を選び続けやすくなります。
   - 既定は **`temperature = 0.7` / `top_k = 25` / `top_p = 1.0`**。話が弾みにくいときは `temperature = 0.75〜0.85`・`top_k = 30〜40` に少し上げ、逆に言い間違いや脱線が多いときは `temperature = 0.55〜0.65`・`top_p = 0.9` に絞ると安定します。
4. **マイク入力が届いているか確認**:
   - 自分が話したときに緑色のユーザー側波形が動いているか確認してください（動かない場合はブラウザのマイク権限・OS 入力デバイスを確認）。

### 発音がこもる・聞き取りにくい／逆に声が硬く不自然なとき（**CFG scale**）
- ホーム画面本体の **CFG scale（`guidance_scale`、`1.0`〜`2.0`、既定 `1.5`）** を再起動なしで調整できます：
  - **上げる（`1.6` 〜 `1.8`）**: 発音がはっきりし、参照音声の声質に忠実になります（`1.9` 以上は硬くなったり歪みやすい）。
  - **下げる（`1.2` 〜 `1.4`）**: 柔らかく自然な抑揚になります（`1.0`〜`1.1` は発音が甘くなったり声質がぶれやすい）。
- **参照音声の品質も大きく効きます**: BGM・残響・音割れのない **5〜15 秒** のクリアな単一話者音声を使うと最も安定します。

---

## 5. WebUI・詳細設定・動画/音声書き出し

### **⚙ 詳細設定** ボタンが見当たらない
- 会話画面の邪魔にならないよう **ホーム画面の右上にのみ表示** し、会話開始と同時に自動で隠れる仕様です。会話を終了してホーム画面へ戻ると再表示されます。
- ホーム画面の言語ドロップダウン（日本語 / English 等）に連動して、ボタン名と中身も日英自動で切り替わります。
- **Temperature / Top-k / Top-p / Seed / 話し始めやすさ** は次回会話から反映、**接続プロファイル** と **会話の録画・録音** は保存後に **ページ再読み込み** で反映されます。

### 長時間通話でブラウザが重い／動画録画を止めたい
- 既定では会話中ずっとブラウザのメモリ上に音声と 1080×1080 映像を保持し続けます。
- **⚙ 詳細設定** → **会話の録画・録音（ブラウザ側）** を次に切り替えると劇的に軽くなります：
  - **`音声のみ（軽量・おすすめ）`**: 綺麗な音声書き出しは残しつつ、映像エンコード負荷と大量メモリ消費をカット。
  - **`オフ（最軽量）`**: 30〜70 分クラスの長時間通話でもブラウザのメモリ増加ゼロ。
- ※これを変更しても、ホーム画面での参照音声マイク録音には影響しません。
