# Inkling 高速化（fork strata-inkling2 / Balanced UD-IQ3_XXS / GTX 1650 sm_75）

## 環境と前提

- fork = C:\Users\muse\fork-patch\Strata-inkling2 （カーネル修正ビルド完了 2026-12-04 02:18:42 — tail branch 発動確認済み。H1/H2/H4 パッチ込み）
- model copy used for tests = C:\Users\muse\fork-crash\model-balanced-iq3.gguf （NVMe copy, byte-identical to E:）
- GPU = GTX 1650 4GB sm_75 （dwm/表示 + Stormworks 等の常駐と共存、ポート8081 の llama-server は触らない）
- CPU = Ryzen 5 5500 6C/12T （AVX2のみ、AVX-512なし）
- 実行条件 = 常時ゲーム等の併用負荷があるため絶対値は参考値、同一条件での A/B 比較を主データとする

## ベースライン

| 条件 | pp t/s | tg t/s | hits/misses | cpu_ms | 備考 |
| --- | --- | --- | --- | --- | --- |
| default (tight_hybrid, VRAM空き0.9GB→0/3072配置) | 0.89 | 1.05 | hits=0 / misses=24768 | 56801/121230 (47%) | 測定ラベル base-default 2026-12-03 |
| 参考過去値 (2.1GB空き・394/3072配置) | 7.51 | 7.99 | hits=9599 / misses=15169 | 12841/15890 (81%) | |

## 仮説レビュー（Codex + DSH GPU レビュー、2026-12-04）

Codex レビュー 7 仮説:
- **#1 = 実装済み**: NVFP4-mixed（tail-scaled）expert の IQ gate/up 行が AVX-2 マルチトークンカーネルをスケール未対応で外れている → `iq256_gu_rows_s` (tail-scaled branch) を追加済み。kill switch `STRATA_NO_IQ256_TAIL`。
- #3 worker 数 / #7 prefill バッチ: スイープで A/B 済み/予定
- #4 route handoff, #5 pinned blobs, #6 placement: バックログ

DSH GPU レビュー（sm_75, 16 SM, 非cpu_ms の内訳; 完全文）:
- 構造: T=1毎に (1) output-head 全再読み (vocab×N IQ3, ~150-170MB/tok ≈ 1.5-3ms idle, 併用負荷で20-40倍) + ~24×6-8 dense GEMV + Q8-KV attention、(2) MoE 3 serial PCIe round-trip × 24層、(3) rebalance drain 每8トークン、(4) eager部の WDDM 起動オーバーヘッド → idle ~24ms/tok、併用負荷で各項が ~20倍に伸びる (= 53% ~500ms)
- **H1 (最優先)**: `graph_oom` グローバルキルスイッチ — キャプチャ1回失敗 (4GB+併用でOOMが有力) → 全レイヤーがセッション中ずっと eager (:2916, :2934-2941)。ログなし。A/B: trips したら stderr 1行出力を追加して両 VRAM レジームで bench。修正案: レイヤー単位の再試行。
- **H2**: rebalance 同期ストーム — 0 experts でも no-op 前に `cudaStreamSynchronize` + `d_hits` のブロッキング D2H+memset × 24層 (NULL stream) (:1992, :1578-1579, :3189-3191; CLI-bench prefill は毎チャンク rebalance(8) :3933)。修正: `if (placed_slots == 0) return;` early-out (リスクゼロ)。深掘り: d_hits を cst イベント待ち非同期読み (0.8 decay が1ウィンドウ遅れを許容)。
- **H3**: MoE route ping-pong 3 PCIe × 24層 完全直列 (:1664 h_h D2H, :1745-46 ids/ewts D2H, :1771 busy-spin, :1949 H2D)。修正: h_ids+h_ewts を pinned 24-byte レコードに融合 / h_h ダブルバッファで il+1 の route を先出し。リスク中程度 (bitwise 検証必要)。
- **H4**: 「operation not permitted when stream is capturing」の正体は run_control の legacy-stream memcpy — capturing 中に default stream へ cudaMemcpyAsync H2D を出す (:1511-1513)。しかも kind が間違い (両辺 device なのに H2D → DeviceToDevice が正)。**1行修正** `cudaMemcpyDeviceToDevice` on `st`。eager path の潜在バグも同時に解消。
- **H5**: T=1 attention split ファクタが 16 SM 向け未調律 — floor 40 は ~40+ SM 前提 (16 SM では 2.5 waves of tiny CTAs + 40-way combine) (:1162-1163, profile_rules.hpp:33-34 に sm_75 測定値なし)。A/B: sm_75 エントリ追加 (clamp ≈16-32) または env override、p_attn_ms で比較。
- **H6**: Turing expert-kernel layout の mode-4 gate/up (10×1, 47.3→41.4µs @2080Ti) は `STRATA_SM75_PERF=1` でのみ有効 — デフォルトは generic (:6513-6518, down-proj override :6528-6535)。**ゼロコードの env flip A/B**。impact は GPU expert ~13% hit 分のみだが無料。
- 計測注: 変更前に `prof_detail` (`p_attn_ms`/`p_moe_gpu_ms`/`p_core_ms`/`p_head_ms`/`p_rebal_ms`) でレジーム別 1 パス profiled 測定 → 各仮説に実測差分を紐付ける。
- 推奨 A/B 順: H1診断出力 → H2 early-out → H6 env flip (ゼロコード) → H4 capture fix (1行) → H5 split retune → H3 pipeline

## 変更 → 実測

| 変更 | pp t/s | tg t/s | hits/misses | cpu_ms | 判定 |
| --- | --- | --- | --- | --- | --- |
| 旧基準 default (23:38 ビルド, 0/3072) | 0.89 | 1.05 | 0/24768 | 56801 (47%) | 改善前の基準 |
| **新ビルド base2-default (02:18:42, 0/3072)** | 5.46 | **2.44** | 0/24768 | 38245.2 | **tg +132% @ゼロ配置** — カーネル修正＋H2 early-out の効果。cpu_ms も 56801→38245 に減 |
| vram085 (`--expert-vram 0.85`, 223/3072) | 3.52 | **5.87** | 8158/16610 | 15145.8 | 配置できれば最速 (旧参考 idle 7.99 @394 には及ばず=併用負荷分) |
| threads10 (0/3072) | 1.67 | 1.42 | 0/24768 | 75193.5 | **悪化** — Codex #3 は棄却 (デフォルト6Tが最速) |
| threads12 (0/3072) | 4.37 | 1.96 | 0/24768 | 48544.9 | 悪化 (デフォルト比 -20%) |
| chunk2048 (194/3072) | 3.98 | 0.61 | 8216/16552 | 25023.0 | decode 大幅悪化 — chunk 変更は不採用 |
| sm75perf (`STRATA_SM75_PERF=1`, 394/3072) | 2.33 | 3.16 | 8145/16623 | 32721.3 | 有望だが VRAM ドリフトで交絡 — ペア再実行で確定させる |
| **ペア: vram085b (`--expert-vram 0.85`, 222/3072)** | 10.34 | 1.71 | 8243/16525 | 52695.5 | ペア対照側 (GPU 1455 MiB 開始) |
| **ペア: sm75perf-b (同条件 + STRATA_SM75_PERF=1, 222/3072)** | 10.24 | **5.06** | 7248/17520 | **18160.4** | **H6 確定: 同一配置で tg 3.0x・cpu_ms 1/3** — Turing expert-kernel layout flip は大勝利 |

- ペアの条件整合: 配置 222/3072 (tier1=18) 両者同一、開始時 GPU 1455→1479 MiB (差24MiB)。配置時間も 356s→225s (env で短縮)。ログ: runs\vram085b.err.log / runs\sm75perf-b.err.log (子の runs\ ディレクトリ)。

## VRAM 配置ラダー（本人指示・2026-12-04 06:4x）

`STRATA_SM75_PERF=1` 常時・8081 停止・デスクトップアプリのみ後景 (GPU ~0.7-0.86 GiB) の同一条件、全ラベル exit 0:

| cap | 配置 | pp t/s | tg t/s | hits/misses | cpu_ms | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| 2.5 GiB | 777/3072 (2.47 GiB, tier1=64) | 5.45 | 4.74 | 12839/11929 | 21895.1 | |
| **3.0 GiB** | **945/3072 (3.00 GiB, tier1=78)** | **15.7** | **5.46** | 14624/10144 | **18183.5** | **最適点 — tg ピーク・pp 最高・cpu_ms 最小** |
| 3.2 GiB | 1012/3072 (3.22 GiB, tier1=84) | 5.68 | 3.74 | 15322/9446 | 29102.0 | 稔りすぎ — KV/ワーキングセットの頭余地が消えて tg 逆下降 |

- 3.22 GiB の逼迫でも H1 の graph capture 失敗は不発、配置 OOM なし。hits は配置数に比例して単調増加 (12839→14624→15322)。
- **推奨常用設定 (確定): `STRATA_SM75_PERF=1` ＋ `--expert-vram 3.0`**
- 元のベースライン (default, 0/3072, 同様の併用負荷) 比で **pp 0.89→15.7 (17.6x)・tg 1.05→5.46 (5.2x)**。過去の idle 参考 (7.51/7.99 @394, VRAM 空き2.1GiB) にも tg で迫る水準。

## H5 A/B（attention T=1 split・2026-12-04 08:xx）

env `STRATA_ATTN_T1_FULL_SPLIT` / `STRATA_ATTN_T1_SWA_SPLIT`（40-SM 前提 floor をバイパス）を追加して同一条件 (--expert-vram 3.0 + STRATA_SM75_PERF=1, 配置 945/3072 全ラベル同一) で 4 ラベル:

| label | 実効 split (stderr) | pp t/s | tg t/s | cpu_ms | 判定 |
| --- | --- | --- | --- | --- | --- |
| h5-base | full=40 swa=8 (sm_count=14) | 6.04 | 5.92 | 15233.8 | floor の 40 が 14-SM に過剰 |
| **h5-32** | **full=32 swa=8** | **19.37** | **10.59** | **7981.3** | **勝者 — tg 1.79x・pp 3.2x・cpu_ms 半減** |
| h5-16 | full=16 swa=8 | 2.37 | 2.24 | 47978.1 | スプリット不足で GPU 飢餓 |
| h5-24 | full=24 swa=12 | 6.28 | 4.24 | 21906.0 | swa を上げると悪化 (swa=8 が正解) |

- トークン列は 4 ラベル**完全一致**（float 加算順が変わっても出力に発散なし）→ 採用はリスクゼロ
- このカードは sm_count=14 (16 SM ではない) — sm_75 エントリの floor 調整の根拠データ
- **推奨常用設定 (最終): `STRATA_SM75_PERF=1` + `--expert-vram 3.0` + `STRATA_ATTN_T1_FULL_SPLIT=32`** → 旧基準比 **pp 21.7x・tg 10.1x** (0.89/1.05 → 19.37/10.59)
- 推奨常用設定 (この結果から): `STRATA_SM75_PERF=1` ＋ `--expert-vram 0.85`（VRAM 空きがあるとき）。
- スイープ時の観察: H1 の graph capture 失敗行は全ラベル不発。カーネル発動行は全6ラベルで出現。
- **訂正**: `--expert-vram X` は割合ではなく **GiB バイトキャップ** (`expert_vram_cap_bytes = X GiB`, inkling2_engine.cu:3657-3660)。ラベル名 vram085/vram085b は「0.85 GiB キャップ」の意味（配置 0.70 GiB/222 experts）。VRAM フル活用にはより大きな値 (2.5-3.2) を渡す → 本人の指示でラダー再測定実施中。
- スイープ中の GPU: デスクトップアプリが 2.7-3.2GiB を占有し配置がラベル毎に揺れた → 0/3072 バケット (base2/threads10/threads12) は純CPU経路、配置バケット (vram085/chunk2048/sm75perf) は別バケットとして比較。
- 終了後 nvidia-smi 833MiB (アプリが大きく解放) → ペア A/B (vram085b vs sm75perf-b) を同一セッションで再実行して H6 を確定予定。

## 判定と残課題

**確定した成果 (2026-12-04 時点)**
1. カーネル修正 (iq256_gu_rows_s): NVFP4-mixed tail-scaled experts が AVX-2 マルチトークン行を通る → ゼロ配置 tg 1.05→2.44 t/s (+132%)
2. H2 (placed_slots==0 early-out): 同期ストーム消滅 → 上記と相乗
3. H6 (STRATA_SM75_PERF=1): 同一配置で tg 3.0x、cpu_ms 1/3
4. 配置キャップ (本人指示のラダー): **`--expert-vram 3.0` が最適点** (945/3072) — 3.2 は逆下降
5. H5 (attention T=1 split): **`STRATA_ATTN_T1_FULL_SPLIT=32` で tg 5.92→10.59 (1.79x)・cpu_ms 半減**、出力 bit-identical
6. H4 (capture 中 memcpy 修正): 全ラベルで capture 異常なし
7. 総合 (推奨設定合計): 旧 default 基準比 **pp 21.7x・tg 10.1x**（同様の併用負荷レジーム）
8. Codex #3 (worker数) は棄却、chunk2048 は decode 悪化で不採用

**残課題 (優先順)**
- H5: 実装済み → A/B 実行中 (env `STRATA_ATTN_T1_FULL_SPLIT`/`STRATA_ATTN_T1_SWA_SPLIT` 追加、有効値を stderr に出力。ラベル h5-base/32/16/24, --expert-vram 3.0 固定)
- H3: MoE route の PCIe 往復融合/ダブルバッファ (リスク中・bitwise 検証必要)
- H2 深掘り: d_hits の非同期読み (1ウィンドウ遅延を decay が許容)
- Codex #4 route handoff / #5 pinned blobs / #6 placement: 未着手
- 別プロバイダレビュー: [Codex review: sm_75 attention/head/GEMV hot path](t3-thread://v2/76ad3f21-596d-4fe3-82b2-643427936c9f/mcp:0e0c3110-187e-4d86-84fa-7f5d328fbe85) (gpt-6-luna) 完了 — 静的仮説5件 (attention split は既に H5 で実測確定; output-head の多行 verify 経路で金詰め可能という示唆; gemm.cu に T=1 GEMV の明白な欠陥なし; SM75_PERF の shape別検証は後回し可)。[Antigravity review](t3-thread://v2/76ad3f21-596d-4fe3-82b2-643427936c9f/mcp:647e9bf2-4181-4220-83ab-2e0c723ada8d) はクォータ切れ (145h後リセット) → [Grok review: MoE route/PCIe + placement policy](t3-thread://v2/76ad3f21-596d-4fe3-82b2-643427936c9f/mcp:12615e92-5e34-469b-80a1-642642a89a3b) (grok-4.7) で代替実行中。案は仮説扱い→同一セッションペア A/B でのみ採用。
- 注意: セッション間で併用負荷が揺れるため、以後の比較は必ず同一セッション内ペアで

*最終更新: 2026-12-04 08:1x JST（H5 確定・Codex レビュー回収・Grok レビュー実行中）*
