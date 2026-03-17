"""
副業職涯研究 - 向量模型分析
使用 multilingual sentence-transformers 進行語意嵌入，
再透過 KMeans 聚類 + UMAP 降維，重新執行五層次 UX 分析框架。
"""

import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
from sklearn.decomposition import PCA
import umap

# ──────────────────────────────────────────
# 1. 載入資料
# ──────────────────────────────────────────
print("=== 載入訪談資料 ===")

df = pd.read_excel(
    "/Users/Claire/Downloads/大副業游擊訪談紀錄表(1).xlsx",
    sheet_name="訪談紀錄",
    header=0
)

df.columns = ["interviewer", "side_job", "reason", "values", "age", "region", "notes"]
df = df.dropna(subset=["side_job"]).reset_index(drop=True)

# 合成全文向量輸入（三欄並聯）
df["full_text"] = df.apply(
    lambda r: f"副業：{r['side_job']}。原因：{r['reason']}。重視：{r['values']}", axis=1
)
df["full_text"] = df["full_text"].fillna("").astype(str)

print(f"有效訪談筆數：{len(df)}")

# ──────────────────────────────────────────
# 2. 語意嵌入
# ──────────────────────────────────────────
print("\n=== 載入向量模型（multilingual-MiniLM-L12-v2）===")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

print("計算語意嵌入中...")
embeddings_full    = model.encode(df["full_text"].tolist(), show_progress_bar=True)
embeddings_reason  = model.encode(df["reason"].fillna("").tolist(), show_progress_bar=False)
embeddings_values  = model.encode(df["values"].fillna("").tolist(), show_progress_bar=False)
embeddings_job     = model.encode(df["side_job"].fillna("").tolist(), show_progress_bar=False)

embeddings_full_n   = normalize(embeddings_full)
embeddings_reason_n = normalize(embeddings_reason)
embeddings_values_n = normalize(embeddings_values)
embeddings_job_n    = normalize(embeddings_job)

print(f"嵌入維度：{embeddings_full.shape}")

# ──────────────────────────────────────────
# 3. 最佳叢集數選擇（Silhouette Score）
# ──────────────────────────────────────────
print("\n=== 尋找最佳 K 值（Silhouette Score）===")
scores = {}
for k in range(3, 10):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(embeddings_full_n)
    s = silhouette_score(embeddings_full_n, labels)
    scores[k] = round(s, 4)
    print(f"  K={k}  Silhouette={s:.4f}")

best_k = max(scores, key=scores.get)
print(f"\n最佳 K 值：{best_k}（Silhouette={scores[best_k]}）")

# ──────────────────────────────────────────
# 4. 聚類：全文 / 原因 / 重視
# ──────────────────────────────────────────
print(f"\n=== KMeans 聚類（K={best_k}）===")

km_full   = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(embeddings_full_n)
km_reason = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(embeddings_reason_n)
km_values = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(embeddings_values_n)

df["cluster_full"]   = km_full.labels_
df["cluster_reason"] = km_reason.labels_
df["cluster_values"] = km_values.labels_

# ──────────────────────────────────────────
# 5. UMAP 降維（供視覺化用，也輸出座標供後續使用）
# ──────────────────────────────────────────
print("\n=== UMAP 降維 ===")
reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=10, min_dist=0.1)
coords_2d = reducer.fit_transform(embeddings_full_n)
df["umap_x"] = coords_2d[:, 0]
df["umap_y"] = coords_2d[:, 1]

# ──────────────────────────────────────────
# 6. 語意相似度分析：五個分析維度的代表查詢
# ──────────────────────────────────────────
print("\n=== 語意相似度：五層次代表性查詢向量 ===")

queries = {
    "環境因素_熟人介紹": "朋友介紹 前同事邀請 透過人脈找到",
    "環境因素_平台發現": "蝦皮 104 APP 平台接案",
    "行為因素_興趣轉化": "興趣 喜歡 熱情 嗜好",
    "行為因素_被動接受": "對方找我 別人問我 朋友拜託",
    "能力評估_技能外溢": "本業延伸 學以致用 本來就會 有經驗",
    "能力評估_學習成長": "學習 成長 新東西 累積 作品集",
    "信念價值觀_金錢": "賺錢 收入 經濟 薪水",
    "信念價值觀_意義": "意義 幫助他人 社會 理念 影響",
    "身分認同_自我實現": "成就感 自我 身分 認可 展現",
    "身分認同_職涯佈局": "職涯 履歷 轉職 發展 能見度",
}

query_embeddings = {
    k: normalize(model.encode([v]))[0]
    for k, v in queries.items()
}

cosine_scores = {}
for qname, qvec in query_embeddings.items():
    sims = embeddings_full_n @ qvec
    cosine_scores[qname] = sims

sim_df = pd.DataFrame(cosine_scores, index=df.index)
df = pd.concat([df, sim_df], axis=1)

# 每筆訪談的主要語意維度
df["dominant_theme"] = sim_df.idxmax(axis=1)

# ──────────────────────────────────────────
# 7. 叢集描述分析
# ──────────────────────────────────────────
print("\n=== 叢集描述分析 ===")

cluster_summary = {}
for c in range(best_k):
    subset = df[df["cluster_full"] == c]
    # 每個叢集中最高頻的 dominant_theme
    top_theme = subset["dominant_theme"].value_counts().idxmax()
    # 平均相似度最高的兩個語意維度
    mean_sims = sim_df.loc[subset.index].mean().sort_values(ascending=False)
    top2_dims = mean_sims.index[:2].tolist()
    cluster_summary[c] = {
        "n": len(subset),
        "top_theme": top_theme,
        "top2_dims": top2_dims,
        "mean_sim_top": round(float(mean_sims.iloc[0]), 4),
        "samples": subset["side_job"].tolist()[:3],
        "reason_samples": subset["reason"].tolist()[:2],
        "values_samples": subset["values"].tolist()[:2],
    }
    print(f"\n  叢集 {c}（n={len(subset)}）")
    print(f"    主要語意維度：{top2_dims}")
    print(f"    代表副業：{subset['side_job'].tolist()[:3]}")

# ──────────────────────────────────────────
# 8. 原因聚類分析
# ──────────────────────────────────────────
print("\n=== 原因叢集分析 ===")

reason_cluster_summary = {}
for c in range(best_k):
    subset = df[df["cluster_reason"] == c]
    reason_cluster_summary[c] = {
        "n": len(subset),
        "samples": subset["reason"].dropna().tolist()[:3],
    }
    print(f"\n  原因叢集 {c}（n={len(subset)}）")
    for s in subset["reason"].dropna().tolist()[:3]:
        print(f"    - {s[:60]}")

# ──────────────────────────────────────────
# 9. 重視項目聚類分析
# ──────────────────────────────────────────
print("\n=== 重視項目叢集分析 ===")

values_cluster_summary = {}
for c in range(best_k):
    subset = df[df["cluster_values"] == c]
    values_cluster_summary[c] = {
        "n": len(subset),
        "samples": subset["values"].dropna().tolist()[:3],
    }
    print(f"\n  重視叢集 {c}（n={len(subset)}）")
    for s in subset["values"].dropna().tolist()[:3]:
        print(f"    - {s[:60]}")

# ──────────────────────────────────────────
# 10. 五層次語意分析結果整理
# ──────────────────────────────────────────
print("\n=== 五層次語意分佈 ===")

layer_map = {
    "環境因素": ["環境因素_熟人介紹", "環境因素_平台發現"],
    "行為因素": ["行為因素_興趣轉化", "行為因素_被動接受"],
    "能力評估": ["能力評估_技能外溢", "能力評估_學習成長"],
    "信念價值觀": ["信念價值觀_金錢", "信念價值觀_意義"],
    "身分認同": ["身分認同_自我實現", "身分認同_職涯佈局"],
}

layer_stats = {}
for layer, dims in layer_map.items():
    layer_mean = sim_df[dims].mean(axis=1)
    high_matches = (layer_mean > layer_mean.quantile(0.6)).sum()
    layer_stats[layer] = {
        "avg_similarity": round(float(layer_mean.mean()), 4),
        "high_match_count": int(high_matches),
        "high_match_pct": round(high_matches / len(df) * 100, 1),
        "top_cases": df.loc[layer_mean.nlargest(3).index, ["side_job", "reason", "values"]].to_dict("records"),
    }
    print(f"\n  [{layer}]")
    print(f"    平均語意相似度：{layer_stats[layer]['avg_similarity']}")
    print(f"    高匹配筆數（>P60）：{high_matches} 筆（{layer_stats[layer]['high_match_pct']}%）")

# ──────────────────────────────────────────
# 11. 儲存所有結果
# ──────────────────────────────────────────
df.to_csv("/Users/Claire/Claude/moonlighting-research/vector_analysis_results.csv", index=False, encoding="utf-8-sig")

results = {
    "best_k": best_k,
    "silhouette_scores": scores,
    "cluster_summary": cluster_summary,
    "reason_cluster_summary": reason_cluster_summary,
    "values_cluster_summary": values_cluster_summary,
    "layer_stats": layer_stats,
    "dominant_theme_distribution": df["dominant_theme"].value_counts().to_dict(),
    "umap_coords": df[["side_job", "cluster_full", "dominant_theme", "umap_x", "umap_y"]].to_dict("records"),
}

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)

with open("/Users/Claire/Claude/moonlighting-research/vector_analysis_output.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2, cls=NumpyEncoder)

print("\n\n✅ 向量分析完成。結果已儲存至：")
print("  - vector_analysis_results.csv")
print("  - vector_analysis_output.json")
