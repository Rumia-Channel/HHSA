# Selection-Error-Targeted Objectives: CPU Design (`Attention Output Distillation` & `Teacher Top-K Ranking Loss`)

## 1. 背景と既存 KL / Restricted KL の構造的限界

`arm3_stage0_L8192` に対する 128K 構造的アブレーション（同一 Hidden State・Q/K/V 上での Oracle 分解）により、以下が確定した。

- **全 8 層誤差の支配要因は Selection Error**:
  - K2048/C8192: **AMR 損失の 79.3%**（`0.1776 / 0.2241`）、**出力 Rel-L2 増加の 72.2%**（`+0.1060 / +0.1469`）。
  - K4096/C16384: **AMR 損失の 79.9%**（`0.1875 / 0.2347`）、**出力 Rel-L2 増加の 73.8%**（`+0.0933 / +0.1265`）。
- **既存 KL 系損失の限界**:
  1. **Full Forward KL** ($\sum_j p_j \log \frac{p_j}{q_j}$): 勾配 $\frac{\partial \mathcal{L}}{\partial s_j} = q_j - p_j$ が数千ブロックの低確率テール全体へ分散するうえ、Value ベクトル $V_t$ のノルムや方向（出力寄与）を一切見ない。
  2. **Restricted Forward KL**（Student Top-K / Union Top-K、`arm6c`/`arm6d`）: 制限集合 $S$ の内部で再正規化するため、**Top-K 境界を跨ぐ内外対比（Teacher Top-K vs 集合外の偽陽性）が勾配から消失**する。結果として 128K K2048 で `arm3_stage0` を更新できなかった。

## 2. 提案目的関数 1: Teacher Top-K Ranking Loss (`compute_teacher_topk_ranking_loss`)

### 数式と設計
既存ストリーミング Teacher 分布 $p_i = \text{teacher\_probs}[i]$（追加 Teacher 計算ゼロ）を用い、各クエリ行 $i$ の有効ブロック集合 $E_i$ を以下に分割する。

- **正例集合 $P_i$**: Teacher 確率上位 $K_i = \min(K_{\text{blk}}, \lfloor \rho_{\max} |E_i| \rfloor)$ ブロック（既定 $K_{\text{blk}}=512$, $\rho_{\max}=0.25$ により短文プレフィックスでも負例比率 $\ge 75\%$ を保証）。
- **ハード負例集合 $N_i$**: $E_i \setminus P_i$ のうち、Student スコア $s_{i,j}$ が高い上位 $M_{\text{neg}}$ ブロック（まさに Selection Error を引き起こす偽陽性ブロック）。

ハード負例の滑らかな境界スコアを LogSumExp で定義し、Teacher 質量重み $\tilde{p}_j = p_j / \sum_{u \in P_i} p_u$ 付き Softplus マージン損失を最小化する。

$$s_{\text{neg}, i} = \tau \left(\log \sum_{j \in N_i} \exp(s_{i,j} / \tau) - \log |N_i|\right)$$

$$\mathcal{L}_{\text{rank}}(i) = \sum_{j \in P_i} \tilde{p}_j \cdot \tau_{\text{sp}} \cdot \text{softplus}\!\left(\frac{m_{\text{rank}} - (s_{i,j} - s_{\text{neg}, i})}{\tau_{\text{sp}}}\right)$$

### Selection Error 削減メカニズムと計算コスト
- **境界集中勾配**: 正例 $P_i$ は常に押し上げられ（負勾配）、集合外の最悪偽陽性 $N_i$ のみが押し下げられる（正勾配）。
- **AMR 直接整合**: $\tilde{p}_j$ 重みにより、質量 0.15 の見落としブロックは質量 0.01 のブロックの 15 倍の勾配を持つ。
- **Leader / Follower 統一適用**: Leader は $E_i =$ 全因果ブロック、Follower は $E_i = C_l \cap \text{causal}$ とすることで、Candidate Pool → Final Top-K の絞り込み劣化（`CRec 0.53 → FRec 0.29`）を直接改善する。
- **追加コスト**: `teacher_c` と `idx_scores` を完全再利用するため、**追加計算時間 < 2%、追加 VRAM < 50 MB**。

## 3. 提案目的関数 2: Attention Output Distillation (`compute_attention_output_distill_loss`)

### 数式と設計
ΔNLL を直接規定する **Attention Output Relative-L2 誤差** を、凍結バックボーンの SDPA 出力 $O_{\text{dense}, i}$（ストリーミング学習パスで既に計算済み・追加コストゼロ）を教師として直接最小化する。

1. **コンパクト Union Support $U_i$**:
   $$U_i = \left(\text{Top-}K_{\text{sup}}(s_i^{\text{det}}) \cup \text{Top-}K_{\text{sup}}(p_i) \cup \text{Sink}\right) \cap E_i$$
   に HHSA 実推論と同一の active current-block recent tail $[q_{\text{blk}} r \dots q_{\text{pos}}]$ を結合する。
2. **微分可能 Log-Sigmoid ブロックゲート**:
   Student スコアの $K$ 位と $K+1$ 位の中点 $\theta_i = \frac{1}{2}(s_{(K)}^{\text{det}} + s_{(K+1)}^{\text{det}})$ を閾値とし、凍結トークンロジット $a_{i,t}^{\text{frozen}}$ に微分可能ゲートを加算する（Sink ブロックおよび active tail はゲート `0.0` 固定）。
   $$\tilde{\alpha}_{i,t} = \text{softmax}_{t \in U_i \cup \text{tail}}\!\left(a_{i,t}^{\text{frozen}} + \log \sigma\!\left(\frac{s_{i,b(t)} - \theta_i}{\tau_g}\right)\right), \qquad \hat{O}_i = \sum_{t} \tilde{\alpha}_{i,t} V_t^{\text{frozen}}$$
3. **Relative-L2 損失**:
   $$\mathcal{L}_{\text{out}}(i) = \frac{1}{H_q} \sum_{h=1}^{H_q} \frac{\|\hat{O}_{i,h} - O_{\text{dense}, i, h}\|_2^2}{\|O_{\text{dense}, i, h}\|_2^2 + \epsilon}$$

### Selection Error 削減メカニズムと計算コスト
- **Value-Aware 勾配**: $\frac{\partial \mathcal{L}_{\text{out}}}{\partial s_{i,b}} \propto (1 - g_{i,b}) \sum_{t \in b} \tilde{\alpha}_{i,t} \langle \nabla_{\hat{O}_i}\mathcal{L}_{\text{out}},\, V_t - \hat{O}_i \rangle$ となり、Attention 質量だけでなく **$V_t$ が Dense 出力誤差をどれだけ縮めるか** に応じてブロック選択を最適化する。
- **GQA・実推論完全整合**: 全 $H_q$ ヘッドの $V_t$ 寄与を合算し、Sink・Active Tail・Block-4 粒度を実推論と一致させる。
- **追加コスト（A100-80GB 見積もり）**: `out_rows = 256`、`row_chunk_size = 16`、`support_topk_blocks = 256`（Union 最大 512 blocks = 2048 tokens）で追加ピーク VRAM **約 70 MB**、Stage 1（64 steps @ 16K）あたりの追加時間 **+15〜25%（+40〜60s ≈ +0.04〜0.06 USD）**。

## 4. 既存 KL との比較サマリ

| 目的関数 | Top-K 境界対比 | Value ($V_t$) 考慮 | 追加計算コスト | 主な役割 |
| --- | :---: | :---: | :---: | --- |
| Full Forward KL（既存） | 弱（テールに希釈） | なし | 基準 (`1.0x`) | 全体分布の大域的キャリブレーション |
| Restricted KL（`arm6c`/`6d`） | なし（集合内再正規化） | なし | `~1.0x` | 集合内の相対確率整合のみ |
| **Teacher Top-K Ranking** | **強（正例 vs ハード負例）** | なし（AMR 重み付） | **`~1.02x`** | **Final Selection Recall / AMR の直接改善** |
| **Attention Output Distill** | **強（中点 $\theta_i$ ゲート）** | **あり（全 GQA ヘッド）** | **`~1.20x`** | **Output Rel-L2 / ΔNLL の直接最小化** |

## 5. CPU 実装・検証状況と今後の分岐候補（GPU 未起動）

- 実装: `src/hhsa/training/selection_objectives.py`
- CPU 単体テスト: `tests/test_selection_objectives.py`（NaN 安全性、正例/ハード負例勾配符号、Recall 改善、Dense 厳密収束、Rel-L2 単調減少の全テスト合格）
- 次期比較アーム案（`arm6e` 結果確認後に承認を得て統合・実行）:
  - **`arm7a`（Teacher Top-K Ranking 単独／弱 KL 併用）**: 最小コスト（`~0.30 USD`）で Selection Error 削減効果を分離検証。
  - **`arm7b`（Attention Output Distillation 単独／弱 KL 併用）**: Value-aware 出力蒸留の Rel-L2 / ΔNLL 削減効果を分離検証（`~0.35 USD`）。
  - **`arm7c`（Ranking + Output Distillation 併用）**: 両者が単独で改善した場合の統合構成。
