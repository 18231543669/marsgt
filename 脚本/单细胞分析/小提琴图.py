# -*- coding: utf-8 -*-
"""
单细胞稀有细胞热图（原始版本）
- 从 sub_label.txt 读取簇标签
- 按用户确认的 7 个细胞类型筛选稀有细胞簇
- 稀有簇 vs 其他稀有簇做差异分析
- 按行归一化（有白色过渡效果）
"""

import os
from datetime import datetime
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
OUT_DIR = os.path.join(PROJECT_DIR, "小提琴图")
os.makedirs(OUT_DIR, exist_ok=True)
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_OUT_DIR = os.path.join(OUT_DIR, RUN_TIMESTAMP)
os.makedirs(RUN_OUT_DIR, exist_ok=True)

RARE_CLUSTER_MAP = {
    15: "ILC",
    16: "Lymph prog",
    8: "MK/E prog",
    18: "Normoblast",
    21: "Plasma cell",
    10: "Proerythroblast",
    12: "cDC2",
}
RARE_CLUSTERS = list(RARE_CLUSTER_MAP.values())
N_TOP_PER_CLUSTER = 5         # 每个稀有簇取 Top5 候选
FINAL_TOP_N = 20              # 最终保留约 20 个基因
N_CANDIDATE = 500             # t检验候选基因数

# 只影响热图展示，不改变原始表达矩阵和 marker 表。
HEATMAP_LOW_PERCENTILE = 5
HEATMAP_HIGH_PERCENTILE = 95
HEATMAP_DISPLAY_GAMMA = 0.70
HEATMAP_CMAP_COLORS = ["#3A83B0", "#F8F4F1", "#D98578"]

# 小提琴图尺寸：全部细胞簇较多，适当压缩宽度，避免图片过长。
RARE_VIOLIN_WIDTH_PER_CLUSTER = 1.25
ALL_VIOLIN_WIDTH_PER_CLUSTER = 0.78
MAX_ALL_VIOLIN_WIDTH = 18

# ====================== 数据读取 ======================
def load_data():
    print("读取基因表达矩阵...")
    with open(os.path.join(DATA_DIR, "sub_gene_cell.mtx"), "rb") as f:
        mtx = sio.mmread(f)
    expr_csr = csr_matrix(mtx)
    n_genes, n_cells = expr_csr.shape
    print(f"   矩阵维度：{n_genes} 基因 × {n_cells} 细胞")

    print("读取基因名...")
    with open(os.path.join(DATA_DIR, "Gene_names.tsv"), "r", encoding="utf-8") as f:
        gene_names = np.array([line.strip() for line in f.readlines()])
    if len(gene_names) > n_genes:
        gene_names = gene_names[:n_genes]

    print("读取细胞簇文本标签...")
    with open(os.path.join(DATA_DIR, "sub_label.txt"), "r", encoding="utf-8") as f:
        labels = np.array([line.strip() for line in f.readlines()])
    if len(labels) > n_cells:
        labels = labels[:n_cells]

    return expr_csr, gene_names, labels


# ====================== 稀有细胞筛选 ======================
def get_rare_clusters(labels_arr):
    """根据用户确认的细胞类型名称筛选稀有细胞簇。"""
    unique, counts = np.unique(labels_arr, return_counts=True)
    count_map = dict(zip(unique, counts))
    print("\n=== 各簇细胞数统计 ===")
    for cluster, count in sorted(zip(unique, counts), key=lambda x: x[1]):
        marker = "  <-- 稀有" if cluster in RARE_CLUSTERS else ""
        print(f"{cluster:20s} : {count:5d}{marker}")

    missing = [cluster for cluster in RARE_CLUSTERS if cluster not in count_map]
    if missing:
        print(f"\n警告：以下稀有细胞类型未在 sub_label.txt 中找到：{missing}")

    rare_clusters = np.array([cluster for cluster in RARE_CLUSTERS if cluster in count_map])
    print(f"\n用户指定稀有细胞簇：{len(rare_clusters)} 个")
    for pred_lab, cluster in RARE_CLUSTER_MAP.items():
        if cluster in count_map:
            print(f"   Label {pred_lab:2d} -> {cluster} ({count_map[cluster]} cells)")
    return rare_clusters


# ====================== Marker基因筛选 ======================
def find_rare_markers(expr_csr, gene_names, labels_arr, rare_clusters):
    n_genes, n_cells = expr_csr.shape
    rare_mask = np.isin(labels_arr, rare_clusters)
    rare_labels = labels_arr[rare_mask]
    rare_indices = np.where(rare_mask)[0]

    print(f"\n稀有细胞总数: {len(rare_indices)} / {n_cells}")

    markers = []

    print(f"\n{'='*80}")
    print(f"开始稀有簇内部差异分析：每个稀有簇 vs 其他稀有簇")
    print(f"{'='*80}\n")

    for cluster in rare_clusters:
        cluster_mask = rare_labels == cluster
        cluster_idx = rare_indices[cluster_mask]
        other_idx = rare_indices[~cluster_mask]

        n_cluster = len(cluster_idx)
        n_other = len(other_idx)

        print(f"---------- 稀有簇 [{cluster}] | 细胞数：{n_cluster} vs {n_other} ----------")

        if n_cluster < 5:
            print(f"   细胞数过少，跳过")
            continue

        cluster_expr = expr_csr[:, cluster_idx].toarray()
        other_expr = expr_csr[:, other_idx].toarray()

        cluster_means = cluster_expr.mean(axis=1)
        other_means = other_expr.mean(axis=1)

        log2fc = np.log2((cluster_means + 1) / (other_means + 1))

        nonzero_mask = (cluster_means > 0) | (other_means > 0)
        candidate_genes = np.where(nonzero_mask)[0]

        if len(candidate_genes) > N_CANDIDATE:
            var_scores = np.var(cluster_expr[candidate_genes, :], axis=1) + np.var(other_expr[candidate_genes, :], axis=1)
            candidate_genes = candidate_genes[np.argsort(var_scores)[-N_CANDIDATE:]]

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

        for idx in top_idx:
            gidx = candidate_genes[idx]
            if log2fc[gidx] > 0:
                markers.append({
                    "gene": gene_names[gidx],
                    "cluster": cluster,
                    "mean_cluster": cluster_means[gidx],
                    "mean_other": other_means[gidx],
                    "log2fc": log2fc[gidx],
                    "p_value": p_values[idx],
                    "score": scores[idx]
                })
                print(f"   基因：{gene_names[gidx]:20s} | log2FC={log2fc[gidx]:7.3f} | p={p_values[idx]:.2e} | score={scores[idx]:8.3f}")

    df = pd.DataFrame(markers)
    print(f"\n{'='*80}")
    print(f"稀有簇正向差异基因总数：{len(df)}")
    print(f"{'='*80}")
    return df


# ====================== 去重并精选Top基因 ======================
def dedup_and_select(marker_df):
    if marker_df.empty:
        print("未找到任何差异基因")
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
    print(f"\n最终用于绘图的Top基因：{len(final_df)}")
    for i, row in final_df.iterrows():
        print(f"{i+1:2d}. {row['gene']:20s} | 所属簇：{row['cluster']:15s} | score={row['score']:.3f}")
    return final_df


# ====================== 绘制热图（公共工具函数） ======================
def _build_heatmap_data(expr_csr, gene_names, labels_arr, marker_df, target_indices, target_labels, color_labels, label_map=None):
    """提取并归一化热图数据"""
    selected_genes = marker_df["gene"].tolist()
    gene_idx_map = {name: i for i, name in enumerate(gene_names)}
    gene_indices = [gene_idx_map[g] for g in selected_genes]

    heat_mat = expr_csr[gene_indices, :][:, target_indices].toarray()

    if label_map is None:
        all_clusters = np.unique(labels_arr)
        cluster_palette = sns.color_palette("Set3", len(all_clusters))
        label_map = {lab: cluster_palette[i] for i, lab in enumerate(all_clusters)}

    sample_colors = [label_map[lab] for lab in color_labels]

    legend_elements = [
        Patch(facecolor=label_map[lab], edgecolor='white', label=lab)
        for lab in np.unique(color_labels)
    ]

    log_mat = np.log1p(heat_mat)
    row_low = np.percentile(log_mat, HEATMAP_LOW_PERCENTILE, axis=1, keepdims=True)
    row_high = np.percentile(log_mat, HEATMAP_HIGH_PERCENTILE, axis=1, keepdims=True)
    denom = np.where(row_high - row_low == 0, 1, row_high - row_low)
    heat_mat_norm = np.clip((log_mat - row_low) / denom, 0, 1)
    heat_mat_norm = np.power(heat_mat_norm, HEATMAP_DISPLAY_GAMMA)
    heat_mat_norm = pd.DataFrame(heat_mat_norm, index=selected_genes)

    return heat_mat_norm, sample_colors, legend_elements, label_map


def plot_rare_heatmap(expr_csr, gene_names, labels_arr, marker_df, rare_clusters):
    """绘制稀有细胞热图"""
    if marker_df.empty:
        print("没有基因可绘制")
        return

    rare_mask = np.isin(labels_arr, rare_clusters)
    rare_labels = labels_arr[rare_mask]
    rare_indices = np.where(rare_mask)[0]

    sort_order = np.argsort([list(rare_clusters).index(lab) for lab in rare_labels])
    sorted_idx = rare_indices[sort_order]
    sorted_labels = rare_labels[sort_order]

    heat_mat_norm, sample_colors, legend_elements, _ = _build_heatmap_data(
        expr_csr, gene_names, labels_arr, marker_df, sorted_idx, sorted_labels, sorted_labels
    )

    gene_cmap = sns.blend_palette(HEATMAP_CMAP_COLORS, as_cmap=True)
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['figure.facecolor'] = 'white'

    print("\n绘制稀有细胞热图...")
    fig_width = max(8, len(rare_clusters) * 1.5)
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
        ncol=min(len(rare_clusters), 6),
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        fontsize=10
    )

    g.ax_heatmap.set_xticklabels([])
    g.ax_heatmap.set_yticklabels(marker_df["gene"].tolist(), fontsize=14)
    g.ax_col_colors.set_yticks([])
    g.ax_row_dendrogram.set_visible(False)
    g.ax_col_dendrogram.set_visible(False)

    plt.suptitle("Rare Cell Marker Genes Heatmap", y=0.8, fontsize=14)
    plt.subplots_adjust(right=0.85, top=0.88)

    if hasattr(g, 'cax'):
        g.cax.set_position([0.1, 0.05, 0.02, 0.6])
        g.cax.set_ylabel("Expression Level", rotation=90, labelpad=10, fontsize=12)

    out_path = os.path.join(RUN_OUT_DIR, "Rare_Cell_Heatmap.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"稀有细胞热图已保存: {out_path}")


def plot_all_cell_heatmap(expr_csr, gene_names, labels_arr, marker_df, rare_clusters):
    """绘制所有细胞热图（用同样的 marker 基因）"""
    if marker_df.empty:
        print("没有基因可绘制")
        return

    # 获取所有唯一簇，按稀有簇优先、然后非稀有簇排序
    all_clusters = np.unique(labels_arr)
    non_rare_clusters = [c for c in all_clusters if c not in rare_clusters]
    ordered_clusters = list(rare_clusters) + non_rare_clusters

    # 按簇顺序排序所有细胞
    cluster_to_order = {lab: i for i, lab in enumerate(ordered_clusters)}
    sort_order = np.argsort([cluster_to_order[lab] for lab in labels_arr])
    sorted_idx = sort_order
    sorted_labels = labels_arr[sort_order]

    # 标记稀有簇的颜色标签（非稀有簇统一灰色或不特殊标记）
    # 为了区分，给所有簇都上色
    heat_mat_norm, sample_colors, legend_elements, _ = _build_heatmap_data(
        expr_csr, gene_names, labels_arr, marker_df, sorted_idx, sorted_labels, sorted_labels
    )

    gene_cmap = sns.blend_palette(HEATMAP_CMAP_COLORS, as_cmap=True)
    plt.rcParams['axes.facecolor'] = 'white'
    plt.rcParams['figure.facecolor'] = 'white'

    print("\n绘制所有细胞热图...")
    fig_width = max(12, len(ordered_clusters) * 2)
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
        ncol=min(len(ordered_clusters), 8),
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        fontsize=9
    )

    g.ax_heatmap.set_xticklabels([])
    g.ax_heatmap.set_yticklabels(marker_df["gene"].tolist(), fontsize=14)
    g.ax_col_colors.set_yticks([])
    g.ax_row_dendrogram.set_visible(False)
    g.ax_col_dendrogram.set_visible(False)

    plt.suptitle("All Cell Marker Genes Heatmap (Rare Cell Markers)", y=0.8, fontsize=14)
    plt.subplots_adjust(right=0.85, top=0.88)

    if hasattr(g, 'cax'):
        g.cax.set_position([0.1, 0.05, 0.02, 0.6])
        g.cax.set_ylabel("Expression Level", rotation=90, labelpad=10, fontsize=12)

    out_path = os.path.join(RUN_OUT_DIR, "All_Cell_Heatmap.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"所有细胞热图已保存: {out_path}")


# ====================== 绘制矩阵式小提琴图 ======================
def plot_violin(expr_csr, gene_names, labels_arr, marker_df, rare_clusters, all_cells=False):
    """绘制矩阵式小提琴图：行=基因，列=簇，与热图布局完全对应"""
    if marker_df.empty:
        print("没有基因可绘制小提琴图")
        return

    selected_genes = marker_df["gene"].tolist()
    gene_idx_map = {name: i for i, name in enumerate(gene_names)}
    gene_indices = [gene_idx_map[g] for g in selected_genes]

    # 统一颜色映射（与热图一致）
    all_clusters = np.unique(labels_arr)
    cluster_palette = sns.color_palette("Set3", len(all_clusters))
    label_map = {lab: cluster_palette[i] for i, lab in enumerate(all_clusters)}

    # 确定簇顺序和细胞范围
    if all_cells:
        ordered_clusters = list(rare_clusters) + [c for c in all_clusters if c not in rare_clusters]
        target_mask = np.ones(len(labels_arr), dtype=bool)
        out_name = "All_Cell_Violin.png"
        title = "Marker Gene Expression in All Cell Clusters"
    else:
        ordered_clusters = list(rare_clusters)
        target_mask = np.isin(labels_arr, rare_clusters)
        out_name = "Rare_Cell_Violin.png"
        title = "Marker Gene Expression in Rare Cell Clusters"

    print(f"\n构建{'全部细胞' if all_cells else '稀有细胞'}小提琴图矩阵...")

    # 提取表达数据（只提取目标细胞，节省内存）
    expr_data = expr_csr[gene_indices, :][:, target_mask].toarray()
    target_labels = labels_arr[target_mask]

    n_genes = len(selected_genes)
    n_clusters = len(ordered_clusters)

    # 创建图形与 GridSpec
    if all_cells:
        fig_width = min(MAX_ALL_VIOLIN_WIDTH, max(14, n_clusters * ALL_VIOLIN_WIDTH_PER_CLUSTER))
    else:
        fig_width = max(10, n_clusters * RARE_VIOLIN_WIDTH_PER_CLUSTER)
    fig_height = max(9, n_genes * 0.62)
    fig = plt.figure(figsize=(fig_width, fig_height))
    from matplotlib.gridspec import GridSpec
    gs = GridSpec(
        n_genes + 2, n_clusters + 1,
        width_ratios=[1] * n_clusters + [0.4],
        height_ratios=[0.3] + [1] * n_genes + [0.6],
        wspace=0.02, hspace=0.02
    )

    # ===== 顶部颜色条（与热图 col_colors 对应）=====
    ax_color = fig.add_subplot(gs[0, :n_clusters])
    for j, cluster in enumerate(ordered_clusters):
        ax_color.add_patch(plt.Rectangle(
            (j, 0), 1, 1,
            facecolor=label_map[cluster],
            edgecolor='white', linewidth=0.5
        ))
    ax_color.set_xlim(0, n_clusters)
    ax_color.set_ylim(0, 1)
    ax_color.axis('off')

    # ===== 主体：每个单元格一个小提琴图 =====
    for i, gene in enumerate(selected_genes):
        # 计算该基因在目标细胞中的表达范围（用于统一行内 y 轴）
        gene_expr = expr_data[i, :]
        valid_vals = gene_expr[gene_expr > 0]
        if len(valid_vals) > 0:
            ymin, ymax = valid_vals.min(), valid_vals.max()
            if ymax - ymin < 0.1:
                ymax = ymin + 0.5
        else:
            ymin, ymax = 0, 1

        for j, cluster in enumerate(ordered_clusters):
            ax = fig.add_subplot(gs[i + 1, j])

            # 获取该簇中该基因的表达值
            cluster_expr = expr_data[i, target_labels == cluster]
            nonzero_expr = cluster_expr[cluster_expr > 0]

            if len(nonzero_expr) > 0:
                parts = ax.violinplot(
                    nonzero_expr, positions=[0.5], widths=0.9,
                    showmeans=False, showmedians=False, showextrema=False
                )
                for pc in parts['bodies']:
                    pc.set_facecolor(label_map[cluster])
                    pc.set_edgecolor('black')
                    pc.set_linewidth(0.3)
                    pc.set_alpha(0.8)

            # 单元格样式：无坐标轴、无边框
            ax.set_xlim(0, 1)
            ax.set_ylim(ymin, ymax * 1.1)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

            # 水平参考线（与示例图中的网格线一致）
            ax.axhline(y=ymin, color='gray', linewidth=0.15, alpha=0.4)
            ax.axhline(y=(ymin + ymax) / 2, color='gray', linewidth=0.15, alpha=0.4)
            ax.axhline(y=ymax, color='gray', linewidth=0.15, alpha=0.4)

    # ===== 右侧基因名 =====
    for i, gene in enumerate(selected_genes):
        ax_label = fig.add_subplot(gs[i + 1, n_clusters])
        ax_label.text(0.1, 0.5, gene, fontsize=9, va='center', ha='left',
                      transform=ax_label.transAxes)
        ax_label.axis('off')

    # ===== 底部簇名 =====
    for j, cluster in enumerate(ordered_clusters):
        ax_label = fig.add_subplot(gs[n_genes + 1, j])
        ax_label.text(0.5, 1.0, cluster, fontsize=8, va='top', ha='center',
                      rotation=45, transform=ax_label.transAxes)
        ax_label.axis('off')

    # ===== 图例 =====
    legend_elements = [
        Patch(facecolor=label_map[lab], edgecolor='white', label=lab)
        for lab in ordered_clusters
    ]
    fig.legend(
        handles=legend_elements,
        loc='upper center',
        ncol=min(len(ordered_clusters), 8),
        bbox_to_anchor=(0.5, 0.98),
        frameon=False,
        fontsize=9
    )

    fig.suptitle(title, y=1.02, fontsize=14)
    out_path = os.path.join(RUN_OUT_DIR, out_name)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"{'全部细胞' if all_cells else '稀有细胞'}小提琴图已保存: {out_path}")


# ====================== 主流程 ======================
if __name__ == "__main__":
    expr_csr, gene_names, labels_arr = load_data()
    rare_clusters = get_rare_clusters(labels_arr)

    if len(rare_clusters) == 0:
        print("没有找到用户指定的稀有细胞簇，请检查 RARE_CLUSTERS 和 sub_label.txt")
        exit(1)

    selected_df = find_rare_markers(expr_csr, gene_names, labels_arr, rare_clusters)
    final_df = dedup_and_select(selected_df)

    marker_path = os.path.join(RUN_OUT_DIR, "Rare_Cell_Top20_Markers.csv")
    final_df.to_csv(marker_path, index=False, encoding="utf-8-sig")
    print(f"Marker 表已保存: {marker_path}")
    plot_rare_heatmap(expr_csr, gene_names, labels_arr, final_df, rare_clusters)
    plot_all_cell_heatmap(expr_csr, gene_names, labels_arr, final_df, rare_clusters)
    plot_violin(expr_csr, gene_names, labels_arr, final_df, rare_clusters, all_cells=False)
    plot_violin(expr_csr, gene_names, labels_arr, final_df, rare_clusters, all_cells=True)

    print(f"\n全部完成！结果保存在：{RUN_OUT_DIR}")
