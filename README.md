# 不同文字表示法與分群演算法對自然語言領域結構之還原能力比較

> **核心問題**：在完全不提供領域與意圖標籤的前提下，不同的文字表示法與分群演算法能否自動還原 CLINC150 的 10 個大領域（Domain）結構？其評估指標是否會出現落差？

* **資料集**：CLINC150（合併 `train`/`val`/`test`，排除 Out-of-Scope，共 **22,500 筆** In-Scope 英文短句；10 個 Domain 各 2,250 筆、150 個 Intent 各 150 筆，0 缺失值）
* **Colab 實作連結**：[點此查看完整程式碼](https://colab.research.google.com/drive/1LdPHAFR6eNQuBsloFmaIZMWaan0KW4cb?usp=sharing)
* **實驗原則**：所有標籤（`domain`、`intent`）僅用於「分層抽樣」與「外部評估指標計算」，**完全不參與文字向量化與分群訓練**。

---

## 1. 研究問題 (Research Questions)

1. **RQ1（文字表示法影響）**：在固定分群演算法下，傳統詞袋模型 **TF-IDF**（字面詞頻重疊）與預訓練語意模型 **Sentence Embedding (`all-MiniLM-L6-v2`)** 在還原 10 個領域結構上有多大差異？
2. **RQ2（演算法假設比較）**：比較不同分群機制的演算法——質心球狀型的 **K-Means**、階層式合併的 **Agglomerative Clustering (Ward linkage)**、以及密度連通型的 **DBSCAN**——在高維短句向量空間中的表現與限制。
3. **RQ3（超參數敏感度）**：系統性調整 K-Means 的群數 $K$ 與 DBSCAN 的半徑門檻 `eps`，觀察兩者在控制 `#clusters`、`#noise` 與分群品質上的差異。
4. **RQ4（評估指標落差與領域混淆分析）**：檢視是否出現「內部幾何指標（Silhouette）分數高，但外部語意一致度（NMI / Purity）低」的現象，並進一步驗證 **Domain (10 類) vs. Intent (150 類)** 的可分性差異。

---

## 2. 實驗設計與資料前處理

### 2.1 文字表示法（與組員共用統一基準）
為避免不同子集重新計算 IDF 產生額外變異，所有向量皆於完整 22,500 筆語料上預先計算並快取：

| 表示法 | 設定細節 | 矩陣維度 | 資料特性 |
| :--- | :--- | :---: | :--- |
| **TF-IDF** (`X_tfidf_full.npz`) | Word-level unigram、轉小寫、保留停用詞、L2 Norm | `22,500 × 6,192` | 非零密度僅 **0.00122 (0.12%)**，極高維稀疏矩陣 |
| **Sentence Embedding** (`X_emb_full.npy`) | `sentence-transformers/all-MiniLM-L6-v2`（未微調）、L2 Norm | `22,500 × 384` | 稠密語意向量，適合以 **Cosine 距離**衡量相似性 |

### 2.2 抽樣策略與評估指標
* **分層抽樣**：考量 `Agglomerative` 與 `DBSCAN` 計算距離矩陣的記憶體成本，使用 `StratifiedShuffleSplit(random_state=42)` 從 10 個領域各抽取 200 筆，建立 **2,000 筆平衡子集**進行公平比較；延伸實驗（`K=10` vs. `K=150`）則額外在**全量 22,500 筆**上執行 K-Means 驗證。
* **內部評估（Internal Evaluation）**：`Silhouette Score (cosine)`（不看真實標籤，純粹評估幾何上的群內緊湊度與群間分離度；計算 DBSCAN 時排除 noise `-1`）。
* **外部評估（External Evaluation）**：`NMI`（Normalized Mutual Information）與 `Purity`（衡量分群結果與真實標籤的一致度）。

---

## 3. 實驗結果與深入分析

### 3.1 六種方法組合效能比較 (RQ1 & RQ2)

| Method | #clusters | #noise | Silhouette (cosine) | NMI | Purity |
| :--- | :---: | :---: | :---: | :---: | :---: |
| TF-IDF + KMeans (K=10) | 10 | 0 | 0.0289 | 0.1259 | 0.2690 |
| TF-IDF + Agglomerative (Ward) | 10 | 0 | 0.0065 | 0.2554 | 0.3405 |
| TF-IDF + DBSCAN (eps=0.35) | 13 | 1921 | **0.6261** | 0.0711 | 0.1395 |
| Embedding + KMeans (K=10) | 10 | 0 | 0.0797 | 0.5218 | 0.5405 |
| **Embedding + Agglomerative (Ward)** | **10** | **0** | **0.0627** | **0.6196** | **0.5890** |
| Embedding + DBSCAN (eps=0.35) | 71 | 999 | 0.3670 | 0.4749 | 0.5710 |

![Method Comparison](fig1_method_comparison.png)

* **Sentence Embedding 全面優於 TF-IDF**：在固定 $K=10$ 下，K-Means 的 NMI 提升超過 4 倍（`0.1259` → `0.5218`），而 **`Embedding + Agglomerative (Ward)`** 取得最佳外部一致度（NMI `0.6196`、Purity `0.5890`）。主因是短句重疊字極少（TF-IDF 密度僅 0.12%），而 Embedding 能捕捉同義表述。
* **Agglomerative (Ward) 優於 K-Means**：在兩種表示法下皆如此，顯示階層式合併在短句語意空間比單純質心切割更具穩定性。
* **高 Silhouette 低 NMI 的評估陷阱 (RQ4)**：`TF-IDF + DBSCAN (eps=0.35)` 拿下全場最高 Silhouette（`0.6261`），卻是全場最低 NMI（`0.0711`）。原因在於它將 **2,000 筆中的 1,921 筆（96.05%）判為雜訊丟棄**，僅對剩餘 79 筆高度重複的句型計算 Silhouette，造成幾何分數虛高但完全失去資料代表性。

---

### 3.2 超參數敏感度分析 (RQ3)

![Hyperparameter Sensitivity](fig2_hyperparameter_sensitivity.png)

| eps (cosine distance) | #clusters | #noise | NMI |
| :---: | :---: | :---: | :---: |
| 0.35 | 71 | 999 | 0.4749 |
| **0.40** | **55** | **710** | **0.4779** |
| 0.45 | 31 | 464 | 0.3152 |
| 0.50 | 16 | 265 | 0.1525 |
| 0.55 | 6 | 129 | 0.0884 |
| 0.60 | 4 | 54 | 0.0388 |
| 0.65 | 1 | 20 | 0.0114 |

* **K-Means ($K = 5 \sim 20$)**：NMI 在 $K=5 \to 8$ 明顯躍升，到達真實領域數 **$K=10$** 附近進入高原期（`0.5218`），之後增加到 $K=15, 20$ 僅微幅上升；但 Silhouette 全程偏低（`0.07～0.10`），顯示高維語意空間中各領域並非完全分離的球狀群集。
* **DBSCAN (`eps = 0.35 ~ 0.65`)**：`eps` 控制局部密度連通半徑而非群數，呈現明顯崩塌效應——`eps=0.40` 時達最佳 NMI（`0.4779`），但仍碎裂為 55 群且含 710 筆雜訊；一旦放寬至 `eps=0.65`，幾乎融合成 **1 個巨型群集**（NMI 崩跌至 `0.0114`）。

---

### 3.3 領域混淆分析 (Domain vs. Cluster Heatmap)

![Domain vs Cluster Heatmap](fig3_domain_cluster_heatmap.png)

* **邊界清晰、還原度高**：`meta`（199/200, 99.5%）、`credit_cards`（193/200, 96.5%）、`banking`（191/200, 95.5%）、`small_talk`（185/200, 92.5%）皆高度集中於單一群集。
* **語意重疊或被拆散**：
  * **Cluster 2（通用對話混合群）**：同時吸納 `meta` (199)、`small_talk` (185) 與 `utility` (128)。
  * **Cluster 1（財務與職場交疊）**：將 `work` (105) 與 `banking` (191) 混在同一群。
  * **領域內部異質性高**：`home` 被拆成 3 大塊（56 / 57 / 58），`travel` 亦分散於多個群集（84 / 58 / 30）。

---

### 3.4 延伸分析：Domain (10 類) vs. Intent (150 類) 可分性比較

| Setting (Embedding) | Silhouette (cos) | NMI (vs 10 Domains) | Purity (vs 10 Domains) | NMI (vs 150 Intents) | Purity (vs 150 Intents) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full (22.5k) K-Means (K=10) | 0.0867 | 0.4908 | 0.5403 | 0.5225 | 0.0666 |
| **Full (22.5k) K-Means (K=150)** | **0.2276** | **0.5834** | **0.9284** | **0.8974** | **0.7915** |
| Sub (2k) Agg-Ward (K=10) | 0.0627 | 0.6196 | 0.5890 | 0.5573 | 0.0945 |
| **Sub (2k) Agg-Ward (K=150)** | **0.2339** | **0.5865** | **0.9215** | **0.8962** | **0.7755** |

* 在 CLINC150 與 `all-MiniLM-L6-v2` 的設定下，**`K=150` 相較 `K=10` 展現出較高的內部幾何緊湊度（Silhouette 升至 ~0.23）與外部標籤一致度（對照 Intent 的 NMI 近 `0.90`、Purity 近 `0.79`）**。
* 先切出 150 個細群再對應回 10 個 Domain，Purity 躍升至 **`0.9284`（全量）/ `0.9215`（子集）**，顯示本資料集中的細意圖可能比人為定義的大領域更容易被此向量空間區分。

---

## 4. 結論與研究限制

* **主要結論**：
  1. 短句分群上 **`Sentence Embedding` 顯著優於 `TF-IDF`**（NMI 最高提升近 4 倍）。
  2. 無監督評估**不可盲信單一內部指標（Silhouette）**，須同時檢視 `#noise` 比例與外部一致性。
  3. 專業領域詞彙明確的類別可被高純度還原，而日常通用對話領域（`meta`、`small_talk`、`utility`）在向量空間中邊界模糊；此發現可與組員的「語意多樣性指標」結果相互呼應。
* **研究限制**：
  1. `Agglomerative` 與 `DBSCAN` 僅於 **2,000 筆分層子集**上執行，未來可進一步驗證全量資料的擴展性。
  2. 本實驗受限於單一資料集（**CLINC150**）與單一輕量模型（**`all-MiniLM-L6-v2`**），尚未驗證其他大型 Embedding 模型（如 BGE-base、Qwen3）或跨資料集（如 WOS）之趨勢是否一致。

---

## 5. 檔案說明與重現方式

| 檔案名稱 | 說明 |
| :--- | :--- |
| `fig1_method_comparison.png` | 六種方法組合之 Silhouette / NMI / Purity 對照長條圖 |
| `fig2_hyperparameter_sensitivity.png` | K-Means ($K$) 與 DBSCAN (`eps`) 超參數敏感度折線圖 |
| `fig3_domain_cluster_heatmap.png` | `Embedding + Agglomerative (Ward)` 領域 × 群集熱力圖 |
| `step2_clustering_comparison.csv` | 方法比較原始數據表 |
| `step4_domain_vs_intent.csv` | Domain (10 類) vs. Intent (150 類) 對照數據表 |

* **環境需求**：Google Colab (Python 3)、`pandas`、`numpy`、`scipy`、`scikit-learn`、`sentence-transformers`、`matplotlib`、`seaborn`。
* 開啟上方 [Colab 實作連結](https://colab.research.google.com/drive/1LdPHAFR6eNQuBsloFmaIZMWaan0KW4cb?usp=sharing) 依序執行即可完整重現所有數據與圖表。# 1151-clinc150-clustering-analysis