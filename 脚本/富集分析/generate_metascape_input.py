# -*- coding: utf-8 -*-
"""
生成 Metascape 上传文件
- 从原始单细胞数据提取每个簇的差异基因
- 输出 Metascape Multiple List 格式 (CSV: Gene,Category)
- 同时输出背景基因集 (Background gene list)
"""

import os
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.sparse import csr_matrix
from scipy import stats

# ====================== 配置 ======================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(PROJECT_DIR, "数据集")
OUT_DIR = os.path.join(PROJECT_DIR, "富集分析输入与结果")
os.makedirs(OUT_DIR, exist_ok=True)

# ---- 可调参数 ----
ANALYSIS_MODE = "rare"       # "rare"=只分析稀有细胞簇, "all"=分析所有簇
RARE_THRESHOLD = 500         # 稀有细胞阈值（细胞数 < 500）
N_TOP_PER_CLUSTER = 50       # 每个簇提取 Top N 差异基因（Metascape建议至少20-50个）
N_CANDIDATE = 2000           # t检验候选基因数
PVALUE_THRESH = 0.05         # p值阈值（可选，None表示不筛选）
MIN_LOG2FC = 0.5             # 最小log2FC（可选，None表示不筛选）

# ====================== 数据读取 ======================
def load_data():
    print("📖 读取基因表达矩阵...")
    with open(os.path.join(DATA_DIR, "sub_gene_cell.mtx"), "rb") as f:
        mtx = sio.mmread(f)
    expr_csr = csr_matrix(mtx)
    n_genes, n_cells = expr_csr.shape
    print(f"   矩阵维度：{n_genes} 基因 × {n_cells} 细胞")

    print("📖 读取基因名...")
    with open(os.path.join(DATA_DIR, "Gene_names.tsv"), "r", encoding="utf-8") as f:
        gene_names = np.array([line.strip() for line in f.readlines()])
    if len(gene_names) > n_genes:
        gene_names = gene_names[:n_genes]

    print("📖 读取细胞簇标签...")
    with open(os.path.join(DATA_DIR, "sub_label.txt"), "r", encoding="utf-8") as f:
        labels = np.array([line.strip() for line in f.readlines()])
    if len(labels) > n_cells:
        labels = labels[:n_cells]

    return expr_csr, gene_names, labels


# ====================== 筛选目标簇 ======================
def get_target_clusters(labels_arr, mode="rare"):
    unique, counts = np.unique(labels_arr, return_counts=True)
    print("\n=== 各簇细胞数统计 ===")
    for u, c in sorted(zip(unique, counts), key=lambda x: x[1]):
        marker = "  <-- 稀有" if c < RARE_THRESHOLD else ""
        print(f"{u:20s} : {c:5d}{marker}")

    if mode == "rare":
        target_clusters = unique[counts < RARE_THRESHOLD]
        print(f"\n✅ 筛选出 {len(target_clusters)} 个稀有细胞簇（< {RARE_THRESHOLD} 细胞）")
    else:
        target_clusters = unique
        print(f"\n✅ 分析全部 {len(target_clusters)} 个细胞簇")

    for r in target_clusters:
        c = counts[unique == r][0]
        print(f"   {r:20s} : {c:5d} 细胞")
    return target_clusters


# ====================== 差异分析：提取每个簇的 Top N 基因 ======================
def find_cluster_markers(expr_csr, gene_names, labels_arr, target_clusters):
    """
    对每个目标簇，做该簇 vs 其他所有簇的差异分析
    提取每个簇的 Top N 正向差异基因
    """
    n_genes = expr_csr.shape[0]
    all_records = []

    print("\n" + "=" * 80)
    print(f"📊 开始差异分析：每个簇 vs 其他所有簇，各取 Top{N_TOP_PER_CLUSTER}")
    print("=" * 80)

    for cluster in target_clusters:
        cluster_idx = np.where(labels_arr == cluster)[0]
        other_idx = np.where(labels_arr != cluster)[0]
        n_cl, n_ot = len(cluster_idx), len(other_idx)

        print(f"\n---------- 簇 [{cluster}] | 细胞数：{n_cl} vs {n_ot} ----------")

        if n_cl < 3:
            print(f"   ⚠️ 细胞数过少({n_cl})，跳过")
            continue

        # 计算均值
        mean_cluster = expr_csr[:, cluster_idx].mean(axis=1).A1
        mean_other = expr_csr[:, other_idx].mean(axis=1).A1

        # log2FC
        log2fc = np.log2((mean_cluster + 1) / (mean_other + 1))

        # 只保留在该簇中高表达的基因
        positive_mask = log2fc > 0
        candidate_genes = np.where(positive_mask)[0]

        # 如果候选太多，按方差筛选加速
        if len(candidate_genes) > N_CANDIDATE:
            cluster_expr_dense = expr_csr[:, cluster_idx].toarray()
            other_expr_dense = expr_csr[:, other_idx].toarray()
            var_scores = np.var(cluster_expr_dense[candidate_genes, :], axis=1) + \
                         np.var(other_expr_dense[candidate_genes, :], axis=1)
            candidate_genes = candidate_genes[np.argsort(var_scores)[-N_CANDIDATE:]]

        # t检验
        p_values = np.ones(len(candidate_genes))
        for i, gene_idx in enumerate(candidate_genes):
            vec_c = expr_csr[gene_idx, cluster_idx].toarray().flatten()
            vec_o = expr_csr[gene_idx, other_idx].toarray().flatten()

            # 过滤标准差都为0的情况
            if np.std(vec_c) == 0 and np.std(vec_o) == 0:
                p_values[i] = 1.0
            else:
                try:
                    _, pval = stats.ttest_ind(vec_c, vec_o, equal_var=False, nan_policy="omit")
                    p_values[i] = pval if not np.isnan(pval) else 1.0
                except Exception:
                    p_values[i] = 1.0

        # 计算综合得分
        scores = -np.log10(np.clip(p_values, 1e-300, 1)) * np.abs(log2fc[candidate_genes])

        # 构建 DataFrame
        tmp_df = pd.DataFrame({
            "gene": [gene_names[g] for g in candidate_genes],
            "cluster": cluster,
            "mean_cluster": mean_cluster[candidate_genes],
            "mean_other": mean_other[candidate_genes],
            "log2fc": log2fc[candidate_genes],
            "p_value": p_values,
            "score": scores
        })

        # 按得分排序
        tmp_df = tmp_df.sort_values("score", ascending=False)

        # 可选：按阈值筛选
        if PVALUE_THRESH is not None:
            tmp_df = tmp_df[tmp_df["p_value"] < PVALUE_THRESH]
        if MIN_LOG2FC is not None:
            tmp_df = tmp_df[tmp_df["log2fc"] > MIN_LOG2FC]

        # 取 Top N
        top_df = tmp_df.head(N_TOP_PER_CLUSTER)

        print(f"   通过筛选的基因数：{len(tmp_df)} | 最终取 Top：{len(top_df)}")
        for _, row in top_df.head(10).iterrows():
            print(f"   基因：{row['gene']:20s} | log2FC={row['log2fc']:7.3f} | p={row['p_value']:.2e} | score={row['score']:8.3f}")
        if len(top_df) > 10:
            print(f"   ... 还有 {len(top_df)-10} 个基因")

        all_records.append(top_df)

    if len(all_records) == 0:
        return pd.DataFrame()

    return pd.concat(all_records, ignore_index=True)


# ====================== 生成 Metascape 格式文件 ======================
def generate_metascape_files(marker_df, gene_names):
    if marker_df.empty:
        print("❌ 未找到任何差异基因，无法生成文件")
        return

    mode_str = "rare" if ANALYSIS_MODE == "rare" else "all"

    # ---- 1. Multiple List CSV (Gene, Category) ----
    # Metascape 支持的格式：第一列基因名，第二列列表名称（cluster名）
    metascape_df = marker_df[["gene", "cluster"]].copy()
    metascape_df.columns = ["Gene", "Category"]

    csv_path = os.path.join(OUT_DIR, f"metascape_{mode_str}_genelists.csv")
    metascape_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n✅ Metascape Multiple List CSV 已保存：{csv_path}")
    print(f"   总基因-簇条目数：{len(metascape_df)}")
    print(f"   各簇基因数统计：")
    print(metascape_df["Category"].value_counts().to_string())

    # ---- 2. 各簇单独的 TXT 文件（备选格式） ----
    for cluster in metascape_df["Category"].unique():
        cluster_genes = metascape_df[metascape_df["Category"] == cluster]["Gene"].tolist()
        safe_name = cluster.replace(' ', '_').replace('/', '-')
        txt_path = os.path.join(OUT_DIR, f"genelist_{safe_name}.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            for g in cluster_genes:
                f.write(g + "\n")

    print(f"✅ 各簇单独 TXT 文件已保存到：{OUT_DIR}")

    # ---- 3. 背景基因集（所有表达的基因） ----
    bg_path = os.path.join(OUT_DIR, "background_genes.txt")
    with open(bg_path, "w", encoding="utf-8") as f:
        for g in gene_names:
            f.write(g + "\n")
    print(f"✅ 背景基因集已保存：{bg_path} ({len(gene_names)} 个基因)")

    # ---- 4. 详细信息表 ----
    detail_path = os.path.join(OUT_DIR, f"marker_genes_detail_{mode_str}.csv")
    marker_df.to_csv(detail_path, index=False, encoding="utf-8-sig")
    print(f"✅ 详细差异基因表已保存：{detail_path}")

    # ---- 打印上传指引 ----
    print("\n" + "=" * 80)
    print("📤 Metascape 上传指引")
    print("=" * 80)
    print(f"""
1. 访问 https://metascape.org/gp/index.html#/main/step1
2. 勾选 【Multiple Gene Lists】
3. 上传文件：{csv_path}
   （CSV格式，第一列 Gene，第二列 Category/Cluster）
4. 物种选择：Human（假设您的是人类数据）
5. 在 Analysis 步骤中，可以上传背景基因集：{bg_path}
   （在 Advanced Options 中设置 Custom Analysis Background）
6. 提交分析

⚠️ 注意事项：
   - 当前每个簇提取了 Top {N_TOP_PER_CLUSTER} 个基因
   - 如果某些簇基因数仍然很少（<10个），Metascape 可能无法给出有意义的富集结果
   - 建议每个簇至少 20-50 个基因，可通过调整 N_TOP_PER_CLUSTER 参数增加
""")


# ====================== 主流程 ======================
if __name__ == "__main__":
    expr_csr, gene_names, labels_arr = load_data()
    target_clusters = get_target_clusters(labels_arr, mode=ANALYSIS_MODE)

    if len(target_clusters) == 0:
        print("❌ 没有找到目标细胞簇")
        exit(1)

    marker_df = find_cluster_markers(expr_csr, gene_names, labels_arr, target_clusters)
    generate_metascape_files(marker_df, gene_names)

    print(f"\n🎉 全部完成！输出目录：{os.path.abspath(OUT_DIR)}")
