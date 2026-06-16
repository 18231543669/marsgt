# -*- coding: utf-8 -*-
"""
单细胞稀有细胞富集分析热图
只分析细胞数较少的稀有细胞簇，减少热图细胞数量，提升可视化效果
"""

import os
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.sparse import csr_matrix
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.preprocessing import MinMaxScaler

# ====================== 配置 ======================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(PROJECT_DIR, "数据集")
OUT_DIR = os.path.join(PROJECT_DIR, "稀有细胞热图结果")
os.makedirs(OUT_DIR, exist_ok=True)

# 用户指定的稀有细胞 pred_label 标签（对应图中：ILC, Lymph prog, MK/E prog, Normoblast, Plasma cell, Proerythroblast, cDC2）
RARE_PRED_LABELS = [15, 16, 8, 18, 21, 10, 12]
N_TOP_PER_CLUSTER = 3         # 每个稀有簇取 Top3 候选
FINAL_TOP_N = 20              # 最终保留约 20 个基因
N_CANDIDATE = 10000           # t检验候选基因数（设大些避免漏掉marker）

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

    print("📖 读取细胞簇文本标签...")
    with open(os.path.join(DATA_DIR, "sub_label.txt"), "r", encoding="utf-8") as f:
        text_labels = np.array([line.strip() for line in f.readlines()])
    if len(text_labels) > n_cells:
        text_labels = text_labels[:n_cells]

    print("📖 读取 pred_label 数字标签...")
    pred_labels = np.load(os.path.join(DATA_DIR, "pred_label.npy"))
    if len(pred_labels) > n_cells:
        pred_labels = pred_labels[:n_cells]

    return expr_csr, gene_names, text_labels, pred_labels


# ====================== 稀有细胞筛选 ======================
def get_rare_clusters(text_labels, pred_labels):
    """根据用户指定的 pred_label 筛选稀有细胞"""
    unique_pred, counts = np.unique(pred_labels, return_counts=True)
    pred_to_text = {}
    for p in unique_pred:
        pred_to_text[p] = text_labels[pred_labels == p][0]

    print("\n=== 各簇细胞数统计 ===")
    for p, c in sorted(zip(unique_pred, counts), key=lambda x: x[1]):
        marker = "  <-- 稀有" if p in RARE_PRED_LABELS else ""
        print(f"Label {p:2d} ({pred_to_text[p]:20s}) : {c:5d}{marker}")

    rare_pred_labels = np.array([p for p in RARE_PRED_LABELS if p in unique_pred])
    rare_text_labels = np.array([pred_to_text[p] for p in rare_pred_labels])
    print(f"\n✅ 用户指定稀有细胞簇：{len(rare_pred_labels)} 个")
    for p, t in zip(rare_pred_labels, rare_text_labels):
        print(f"   Label {p:2d} -> {t}")
    return rare_pred_labels, rare_text_labels


# ====================== Marker基因筛选 ======================
def find_rare_markers(expr_csr, gene_names, text_labels, pred_labels, rare_pred_labels, rare_text_labels):
    n_genes, n_cells = expr_csr.shape
    rare_mask = np.isin(pred_labels, rare_pred_labels)
    rare_pred = pred_labels[rare_mask]
    rare_indices = np.where(rare_mask)[0]

    print(f"\n🔍 稀有细胞总数: {len(rare_indices)} / {n_cells}")

    markers = []

    print(f"\n{'='*80}")
    print(f"📊 开始稀有簇差异分析：每个稀有簇 vs 所有其他细胞")
    print(f"{'='*80}\n")

    for pred_lab, text_lab in zip(rare_pred_labels, rare_text_labels):
        cluster_mask = rare_pred == pred_lab
        cluster_idx = rare_indices[cluster_mask]
        # 差异分析：稀有簇 vs 所有其他细胞
        other_idx = np.where(pred_labels != pred_lab)[0]

        n_cluster = len(cluster_idx)
        n_other = len(other_idx)

        print(f"---------- 稀有簇 [{text_lab}] (Label {pred_lab}) | 细胞数：{n_cluster} vs {n_other} ----------")

        if n_cluster < 5:
            print(f"   ⚠️ 细胞数过少，跳过")
            continue

        cluster_expr = expr_csr[:, cluster_idx].toarray()
        other_expr = expr_csr[:, other_idx].toarray()

        cluster_means = cluster_expr.mean(axis=1)
        other_means = other_expr.mean(axis=1)

        log2fc = np.log2((cluster_means + 1) / (other_means + 1))

        # 候选基因：在稀有簇或其他细胞中有表达的基因
        nonzero_mask = (cluster_means > 0) | (other_means > 0)
        candidate_genes = np.where(nonzero_mask)[0]
        print(f"   候选基因数（nonzero）: {len(candidate_genes)}")

        # 如果候选基因太多，用方差筛选加速；否则全量检验
        if len(candidate_genes) > N_CANDIDATE:
            var_scores = np.var(cluster_expr[candidate_genes, :], axis=1) + np.var(other_expr[candidate_genes, :], axis=1)
            candidate_genes = candidate_genes[np.argsort(var_scores)[-N_CANDIDATE:]]
            print(f"   方差筛选后候选基因数: {len(candidate_genes)}")

        p_values = np.ones(len(candidate_genes))
        for i, gene_idx in enumerate(candidate_genes):
            try:
                _, pval = stats.ttest_ind(
                    cluster_expr[gene_idx, :],
                    other_expr[gene_idx, :],
                    equal_var=False,
                    nan_policy="omit"
                )
                p_values[i] = pval if not np.isnan(pval) else 1.0
            except Exception:
                p_values[i] = 1.0

        scores = -np.log10(np.clip(p_values, 1e-300, 1)) * np.abs(log2fc[candidate_genes])

        top_idx = np.argsort(scores)[-N_TOP_PER_CLUSTER:][::-1]

        found = 0
        for idx in top_idx:
            gidx = candidate_genes[idx]
            if log2fc[gidx] > 0:
                markers.append({
                    "gene": gene_names[gidx],
                    "cluster": text_lab,
                    "mean_cluster": cluster_means[gidx],
                    "mean_other": other_means[gidx],
                    "log2fc": log2fc[gidx],
                    "p_value": p_values[idx],
                    "score": scores[idx]
                })
                print(f"   基因：{gene_names[gidx]:20s} | log2FC={log2fc[gidx]:7.3f} | p={p_values[idx]:.2e} | score={scores[idx]:8.3f}")
                found += 1

        if found == 0:
            print(f"   ⚠️ 未找到正向差异基因")

    df = pd.DataFrame(markers)
    print(f"\n{'='*80}")
    print(f"✅ 稀有簇正向差异基因总数：{len(df)}")
    print(f"{'='*80}")
    return df


# ====================== 去重并精选Top基因 ======================
def dedup_and_select(marker_df):
    if marker_df.empty:
        print("⚠️ 未找到任何差异基因")
        return marker_df

    marker_df = marker_df.sort_values("score", ascending=False)
    seen = set()
    selected = []

    for _, row in marker_df.iterrows():
        if row["gene"] not in seen:
            seen.add(row["gene"])
            selected.append(row)
        if len(selected) >= FINAL_TOP_N:
            break

    final_df = pd.DataFrame(selected)
    print(f"\n📋 最终用于绘图的Top基因：{len(final_df)}")
    for i, row in final_df.iterrows():
        print(f"{i+1:2d}. {row['gene']:20s} | 所属簇：{row['cluster']:15s} | score={row['score']:.3f}")
    return final_df


# ====================== 绘制热图 ======================
def plot_rare_heatmap(expr_csr, gene_names, text_labels, pred_labels, marker_df, rare_pred_labels, rare_text_labels):
    if marker_df.empty:
        print("⚠️ 没有基因可绘制")
        return

    selected_genes = marker_df["gene"].tolist()
    gene_idx_map = {name: i for i, name in enumerate(gene_names)}
    gene_indices = [gene_idx_map[g] for g in selected_genes]

    rare_mask = np.isin(pred_labels, rare_pred_labels)
    rare_pred = pred_labels[rare_mask]
    rare_indices = np.where(rare_mask)[0]

    # 按用户指定的稀有标签顺序排序
    sort_order = np.argsort([list(rare_pred_labels).index(p) for p in rare_pred])
    sorted_idx = rare_indices[sort_order]
    sorted_pred = rare_pred[sort_order]

    heat_mat = expr_csr[gene_indices, :][:, sorted_idx].toarray()

    unique_pred = rare_pred_labels
    unique_text = rare_text_labels
    cluster_palette = sns.color_palette("Set3", len(unique_pred))
    label_map = {text: cluster_palette[i] for i, text in enumerate(unique_text)}
    sample_colors = [label_map[text_labels[i]] for i in sorted_idx]

    legend_elements = [
        Patch(facecolor=label_map[text], edgecolor='white', label=text)
        for text in unique_text
    ]

    gene_cmap = sns.blend_palette(["#3A83B0", "#f5f5f5", "#DF464A"], as_cmap=True)
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['figure.facecolor'] = 'white'

    # 按基因/行归一化
    scaler = MinMaxScaler()
    heat_mat_norm = scaler.fit_transform(heat_mat.T).T
    heat_mat_norm = pd.DataFrame(heat_mat_norm, index=selected_genes)

    print("\n🎨 绘制稀有细胞热图...")
    fig_width = max(8, len(unique_pred) * 1.5)
    g = sns.clustermap(
        heat_mat_norm,
        cmap=gene_cmap,
        row_cluster=False,
        col_cluster=False,
        col_colors=sample_colors,
        linewidths=0,
        figsize=(fig_width, 10),
        cbar_kws={"label": "Expression Level", "orientation": "vertical"},
        cbar_pos=(0.02, 0.15, 0.03, 0.5)
    )

    g.fig.legend(
        handles=legend_elements,
        loc='upper center',
        ncol=min(len(unique_pred), 6),
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        fontsize=10
    )

    g.ax_heatmap.set_xticklabels([])
    g.ax_heatmap.set_yticklabels(selected_genes, fontsize=14)
    g.ax_col_colors.set_yticks([])
    g.ax_row_dendrogram.set_visible(False)
    g.ax_col_dendrogram.set_visible(False)

    plt.suptitle("Rare Cell Marker Genes Heatmap", y=0.8, fontsize=14)
    plt.subplots_adjust(right=0.85, top=0.88)

    if hasattr(g, 'cax'):
        g.cax.set_position([0.1, 0.05, 0.02, 0.6])
        g.cax.set_ylabel("Expression Level", rotation=90, labelpad=10, fontsize=12)

    plt.savefig(os.path.join(OUT_DIR, "Rare_Cell_Heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("✅ 稀有细胞热图已保存")


# ====================== 主流程 ======================
if __name__ == "__main__":
    expr_csr, gene_names, text_labels, pred_labels = load_data()
    rare_pred_labels, rare_text_labels = get_rare_clusters(text_labels, pred_labels)

    if len(rare_pred_labels) == 0:
        print("⚠️ 没有找到稀有细胞簇")
        exit(1)

    selected_df = find_rare_markers(expr_csr, gene_names, text_labels, pred_labels, rare_pred_labels, rare_text_labels)
    final_df = dedup_and_select(selected_df)

    final_df.to_csv(os.path.join(OUT_DIR, "Rare_Cell_Top20_Markers.csv"), index=False, encoding="utf-8-sig")
    plot_rare_heatmap(expr_csr, gene_names, text_labels, pred_labels, final_df, rare_pred_labels, rare_text_labels)

    print(f"\n🎉 全部完成！结果保存在：{OUT_DIR}")
