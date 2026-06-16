#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
MarsGT UMAP 稀有细胞高亮可视化
================================
基于 visualize_umap_v2.py 修改，只突出显示稀有细胞类型。
丰富细胞显示为灰色背景，稀有细胞保留颜色并加椭圆标注。

运行: python visualize_umap_rare_only.py
"""

# ╔══════════════════════════════════════════════════════════════╗
# ║                    在这里修改所有配置                         ║
# ╚══════════════════════════════════════════════════════════════╝

import os

# ---------- 路径配置 ----------
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
INPUT_DIR   = os.path.join(PROJECT_DIR, "数据集")
RESULT_DIR  = os.path.join(PROJECT_DIR, "数据集")
SAVE_DIR    = os.path.join(PROJECT_DIR, "UMAP图片")

# ---------- UMAP参数（调这些来改变布局） ----------
N_NEIGHBORS  = 15       # 试 15, 20, 30
MIN_DIST     = 0.5      # 试 0.1, 0.3, 0.5
N_HVG        = 2000     # 高变基因数
N_PCS        = 50       # PCA维度
RANDOM_STATE = 42       # 随机种子，换种子换布局

# ---------- 绘图参数 ----------
POINT_SIZE      = 3     # 散点大小
RARE_THRESHOLD  = 0.03  # 稀有细胞阈值 (3%)
DPI             = 300   # 图片分辨率

# ╔══════════════════════════════════════════════════════════════╗
# ║                    以下代码不需要修改                         ║
# ╚══════════════════════════════════════════════════════════════╝

import os
import numpy as np
import scipy.sparse as sp
import scipy.io as sio
import scanpy as sc
import anndata as ad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
from collections import Counter
from scipy.optimize import linear_sum_assignment


def hungarian_mapping(true_labels, pred_labels):
    """匈牙利算法: 预测簇 -> 真实标签，允许多对一"""
    true_ids = np.unique(true_labels)
    pred_ids = np.unique(pred_labels)
    n_true, n_pred = len(true_ids), len(pred_ids)

    confusion = np.zeros((n_pred, n_true))
    true_to_idx = {t: i for i, t in enumerate(true_ids)}
    pred_to_idx = {p: i for i, p in enumerate(pred_ids)}

    for t, p in zip(true_labels, pred_labels):
        confusion[pred_to_idx[p], true_to_idx[t]] += 1

    n = max(n_pred, n_true)
    cost = np.zeros((n, n))
    cost[:n_pred, :n_true] = confusion
    row_ind, col_ind = linear_sum_assignment(cost, maximize=True)

    mapping = {}
    for r, c in zip(row_ind, col_ind):
        if r < n_pred and c < n_true:
            mapping[pred_ids[r]] = true_ids[c]

    for pid in pred_ids:
        if pid not in mapping:
            mask = pred_labels == pid
            mapping[pid] = Counter(true_labels[mask]).most_common(1)[0][0]

    correct = sum(1 for t, p in zip(true_labels, pred_labels) if mapping.get(p) == t)
    return correct / len(true_labels), mapping


def build_color_map(cell_types):
    """为所有细胞类型生成颜色"""
    colors = [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
        '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf',
        '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5',
        '#c49c94', '#f7b6d2', '#c7c7c7', '#dbdb8d', '#9edae5',
        '#393b79', '#637939', '#8c6d31', '#843c39', '#7b4173',
        '#5254a3', '#6b6ecf', '#b5cf6b', '#e7ba52', '#d6616b',
    ]
    return {ct: colors[i % len(colors)] for i, ct in enumerate(sorted(cell_types))}


def compute_umap(RNA_matrix):
    """论文方法: normalize → HVG → PCA → UMAP"""
    print(f"\n计算PCA→UMAP (n_neighbors={N_NEIGHBORS}, min_dist={MIN_DIST}, seed={RANDOM_STATE})")

    X = RNA_matrix.T
    if sp.issparse(X):
        X = X.tocsr()

    adata = ad.AnnData(X)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=min(N_HVG, adata.n_vars))
    adata = adata[:, adata.var.highly_variable].copy()
    sc.pp.scale(adata, max_value=10)

    n_pcs = min(N_PCS, min(adata.n_obs, adata.n_vars) - 1)
    sc.tl.pca(adata, n_comps=n_pcs, random_state=RANDOM_STATE)
    sc.pp.neighbors(adata, n_pcs=n_pcs, n_neighbors=N_NEIGHBORS, random_state=RANDOM_STATE)
    sc.tl.umap(adata, min_dist=MIN_DIST, random_state=RANDOM_STATE)

    coords = adata.obsm['X_umap']
    print(f"  完成: x=[{coords[:,0].min():.1f}, {coords[:,0].max():.1f}], "
          f"y=[{coords[:,1].min():.1f}, {coords[:,1].max():.1f}]")
    return coords


# ============================================================
# 稀有细胞专用绘图函数
# ============================================================

def classify_rare_abundant(true_labels):
    """将细胞类型分为稀有和丰富两类"""
    total = len(true_labels)
    type_counts = Counter(true_labels)

    rare_types = set()
    abundant_types = set()
    for ct, count in type_counts.items():
        ratio = count / total
        if ratio < RARE_THRESHOLD and count >= 3:
            rare_types.add(ct)
        else:
            abundant_types.add(ct)

    return rare_types, abundant_types, type_counts


def plot_rare_vs_all(umap, true_labels, color_map, save_path):
    """图1: 左=全细胞类型; 右=稀有细胞高亮(丰富细胞灰色)"""
    print(f"  绘制 {os.path.basename(save_path)}")

    total = len(true_labels)
    rare_types, abundant_types, type_counts = classify_rare_abundant(true_labels)
    all_types = sorted(color_map.keys())

    print(f"    稀有类型 ({len(rare_types)}): {sorted(rare_types)}")
    print(f"    丰富类型 ({len(abundant_types)}): {sorted(abundant_types)}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(26, 10))

    # ---- 左图: 全部细胞正常着色 ----
    for ct in all_types:
        mask = true_labels == ct
        if mask.sum() > 0:
            ax1.scatter(umap[mask, 0], umap[mask, 1], c=color_map[ct],
                       s=POINT_SIZE, label=ct, alpha=0.7, edgecolors='none')
    ax1.set_xlabel('UMAP-1', fontsize=12)
    ax1.set_ylabel('UMAP-2', fontsize=12)
    ax1.set_title('All Cell Types', fontsize=14, fontweight='bold')
    ax1.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=7,
               markerscale=3, frameon=True)

    # ---- 右图: 丰富细胞灰色 + 稀有细胞彩色高亮 ----
    # 先画丰富细胞（灰色背景）
    abundant_handled = False
    for ct in sorted(abundant_types):
        mask = true_labels == ct
        if mask.sum() > 0:
            label = 'Abundant' if not abundant_handled else None
            ax2.scatter(umap[mask, 0], umap[mask, 1], c='lightgray',
                       s=POINT_SIZE, label=label, alpha=0.35, edgecolors='none',
                       zorder=1)
            abundant_handled = True

    # 再画稀有细胞（彩色，在上层）
    for ct in sorted(rare_types):
        mask = true_labels == ct
        count = type_counts[ct]
        pct = count / total * 100
        ax2.scatter(umap[mask, 0], umap[mask, 1], c=color_map[ct],
                   s=POINT_SIZE, label=f"{ct} ({count}, {pct:.1f}%)",
                   alpha=0.9, edgecolors='none', zorder=10)

    # 椭圆标注稀有细胞
    for ct in sorted(rare_types):
        coords = umap[true_labels == ct]
        cx, cy = np.median(coords[:, 0]), np.median(coords[:, 1])
        q75_x, q25_x = np.percentile(coords[:, 0], [75, 25])
        q75_y, q25_y = np.percentile(coords[:, 1], [75, 25])
        width = max((q75_x - q25_x) * 3, 1.5)
        height = max((q75_y - q25_y) * 3, 1.5)

        ratio = type_counts[ct] / total
        is_extreme = ratio < 0.01
        ellipse = Ellipse((cx, cy), width, height, fill=False,
                         linestyle='--' if is_extreme else '-.',
                         linewidth=1.5,
                         color='purple' if is_extreme else 'darkorange',
                         alpha=0.7, zorder=5)
        ax2.add_patch(ellipse)

    ax2.set_xlabel('UMAP-1', fontsize=12)
    ax2.set_ylabel('UMAP-2', fontsize=12)
    ax2.set_title('Rare Cell Types Highlighted', fontsize=14, fontweight='bold')

    # 双图例: 稀有类型 颜色图例 + 椭圆线型图例
    legend_lines = [
        Line2D([0], [0], linestyle='--', color='purple',
               label='Extremely rare (<1%)'),
        Line2D([0], [0], linestyle='-.', color='darkorange',
               label=f'Rare (<{RARE_THRESHOLD*100:.0f}%)'),
    ]
    leg_ellipse = ax2.legend(handles=legend_lines, loc='lower left',
                             fontsize=8, title='Ellipse', frameon=True)
    ax2.add_artist(leg_ellipse)
    ax2.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=7,
               markerscale=3, frameon=True)

    # 统一坐标范围
    xlim = [min(ax1.get_xlim()[0], ax2.get_xlim()[0]),
            max(ax1.get_xlim()[1], ax2.get_xlim()[1])]
    ylim = [min(ax1.get_ylim()[0], ax2.get_ylim()[0]),
            max(ax1.get_ylim()[1], ax2.get_ylim()[1])]
    ax1.set_xlim(xlim); ax2.set_xlim(xlim)
    ax1.set_ylim(ylim); ax2.set_ylim(ylim)

    plt.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def plot_rare_standalone(umap, true_labels, color_map, save_path):
    """图2: 单图 — 仅稀有细胞高亮，丰富细胞灰色背景"""
    print(f"  绘制 {os.path.basename(save_path)}")

    total = len(true_labels)
    rare_types, abundant_types, type_counts = classify_rare_abundant(true_labels)

    fig, ax = plt.subplots(1, 1, figsize=(14, 11))

    # ---- 丰富细胞灰色背景 ----
    for ct in sorted(abundant_types):
        mask = true_labels == ct
        if mask.sum() > 0:
            ax.scatter(umap[mask, 0], umap[mask, 1], c='lightgray',
                      s=POINT_SIZE, alpha=0.3, edgecolors='none', zorder=1)

    # ---- 稀有细胞彩色高亮 ----
    for ct in sorted(rare_types):
        mask = true_labels == ct
        count = type_counts[ct]
        pct = count / total * 100
        ax.scatter(umap[mask, 0], umap[mask, 1], c=color_map[ct],
                  s=POINT_SIZE,
                  label=f"{ct} ({count}, {pct:.1f}%)",
                  alpha=0.9, edgecolors='none', zorder=10)

    # ---- 椭圆标注 ----
    for ct in sorted(rare_types):
        coords = umap[true_labels == ct]
        cx, cy = np.median(coords[:, 0]), np.median(coords[:, 1])
        q75_x, q25_x = np.percentile(coords[:, 0], [75, 25])
        q75_y, q25_y = np.percentile(coords[:, 1], [75, 25])
        width = max((q75_x - q25_x) * 3, 1.5)
        height = max((q75_y - q25_y) * 3, 1.5)

        ratio = type_counts[ct] / total
        is_extreme = ratio < 0.01
        ellipse = Ellipse((cx, cy), width, height, fill=False,
                         linestyle='--' if is_extreme else '-.',
                         linewidth=1.8,
                         color='purple' if is_extreme else 'darkorange',
                         alpha=0.75, zorder=5)
        ax.add_patch(ellipse)

    ax.set_xlabel('UMAP-1', fontsize=12)
    ax.set_ylabel('UMAP-2', fontsize=12)
    ax.set_title('Rare Cell Populations', fontsize=14, fontweight='bold')

    # 图例
    legend_lines = [
        Line2D([0], [0], linestyle='--', color='purple',
               label='Extremely rare (<1%)'),
        Line2D([0], [0], linestyle='-.', color='darkorange',
               label=f'Rare (<{RARE_THRESHOLD*100:.0f}%)'),
    ]
    leg_ellipse = ax.legend(handles=legend_lines, loc='lower left',
                            fontsize=8, title='Ellipse', frameon=True)
    ax.add_artist(leg_ellipse)
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=7,
              markerscale=3, frameon=True)

    pad = 1.5
    ax.set_xlim(umap[:, 0].min() - pad, umap[:, 0].max() + pad)
    ax.set_ylim(umap[:, 1].min() - pad, umap[:, 1].max() + pad)

    plt.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)


def plot_rare_predicted(umap, pred_mapped, Node_Ids, color_map, save_path):
    """图3: 仅用预测结果(Node_Ids细胞)，稀有类型高亮，丰富类型灰色背景"""
    print(f"  绘制 {os.path.basename(save_path)}")

    # 只取被预测的细胞
    umap_sub = umap[Node_Ids]
    pred_sub = np.array(pred_mapped)[Node_Ids]

    total = len(pred_sub)
    type_counts = Counter(pred_sub)

    rare_types = set()
    abundant_types = set()
    for ct, count in type_counts.items():
        ratio = count / total
        if ratio < RARE_THRESHOLD and count >= 3:
            rare_types.add(ct)
        else:
            abundant_types.add(ct)

    print(f"    预测稀有类型 ({len(rare_types)}): {sorted(rare_types)}")
    print(f"    预测丰富类型 ({len(abundant_types)}): {sorted(abundant_types)}")

    fig, ax = plt.subplots(1, 1, figsize=(14, 11))

    # ---- 丰富细胞灰色背景 ----
    for ct in sorted(abundant_types):
        mask = pred_sub == ct
        if mask.sum() > 0:
            ax.scatter(umap_sub[mask, 0], umap_sub[mask, 1], c='lightgray',
                      s=POINT_SIZE, alpha=0.3, edgecolors='none', zorder=1)

    # ---- 稀有细胞彩色高亮 ----
    for ct in sorted(rare_types):
        mask = pred_sub == ct
        count = type_counts[ct]
        pct = count / total * 100
        color = color_map.get(ct, '#7f7f7f')
        ax.scatter(umap_sub[mask, 0], umap_sub[mask, 1], c=color,
                  s=POINT_SIZE,
                  label=f"{ct} ({count}, {pct:.1f}%)",
                  alpha=0.9, edgecolors='none', zorder=10)

    # ---- 椭圆标注 ----
    for ct in sorted(rare_types):
        coords = umap_sub[pred_sub == ct]
        if len(coords) < 3:
            continue
        cx, cy = np.median(coords[:, 0]), np.median(coords[:, 1])
        q75_x, q25_x = np.percentile(coords[:, 0], [75, 25])
        q75_y, q25_y = np.percentile(coords[:, 1], [75, 25])
        width = max((q75_x - q25_x) * 3, 1.5)
        height = max((q75_y - q25_y) * 3, 1.5)

        ratio = type_counts[ct] / total
        is_extreme = ratio < 0.01
        ellipse = Ellipse((cx, cy), width, height, fill=False,
                         linestyle='--' if is_extreme else '-.',
                         linewidth=1.8,
                         color='purple' if is_extreme else 'darkorange',
                         alpha=0.75, zorder=5)
        ax.add_patch(ellipse)

    ax.set_xlabel('UMAP-1', fontsize=12)
    ax.set_ylabel('UMAP-2', fontsize=12)
    ax.set_title('Predicted Rare Cell Populations', fontsize=14, fontweight='bold')

    legend_lines = [
        Line2D([0], [0], linestyle='--', color='purple',
               label='Extremely rare (<1%)'),
        Line2D([0], [0], linestyle='-.', color='darkorange',
               label=f'Rare (<{RARE_THRESHOLD*100:.0f}%)'),
    ]
    leg_ellipse = ax.legend(handles=legend_lines, loc='lower left',
                            fontsize=8, title='Ellipse', frameon=True)
    ax.add_artist(leg_ellipse)
    ax.legend(bbox_to_anchor=(1.01, 1), loc='upper left', fontsize=7,
              markerscale=3, frameon=True)

    pad = 1.5
    ax.set_xlim(umap_sub[:, 0].min() - pad, umap_sub[:, 0].max() + pad)
    ax.set_ylim(umap_sub[:, 1].min() - pad, umap_sub[:, 1].max() + pad)

    plt.tight_layout()
    fig.savefig(save_path, dpi=DPI, bbox_inches='tight')
    plt.close(fig)


# ============================================================
# 主流程
# ============================================================

if __name__ == '__main__':

    os.makedirs(SAVE_DIR, exist_ok=True)

    # ---- 1. 加载数据 ----
    print("="*60)
    print("1. 加载数据")
    print("="*60)

    with open(os.path.join(INPUT_DIR, 'sub_gene_cell.mtx'), 'rb') as f:
        RNA_matrix = sio.mmread(f).tocsr()
    n_genes, n_cells = RNA_matrix.shape
    print(f"  RNA: {n_genes} genes x {n_cells} cells")

    true_label = np.loadtxt(os.path.join(INPUT_DIR, 'sub_label.txt'), dtype=str, delimiter='\t')
    print(f"  真实标签: {len(true_label)}, 类型数: {len(np.unique(true_label))}")

    pred_path = os.path.join(RESULT_DIR, 'pred_label.npy')
    if not os.path.exists(pred_path):
        pred_path = os.path.join(RESULT_DIR, 'pred.npy')
    pred_label = np.load(pred_path)
    print(f"  预测标签: {len(pred_label)}, 簇数: {len(np.unique(pred_label))}")

    node_path = os.path.join(RESULT_DIR, 'Node_Ids.npy')
    Node_Ids = np.load(node_path) if os.path.exists(node_path) else np.arange(n_cells)
    print(f"  Node_Ids: {len(Node_Ids)} cells")

    # ---- 2. 计算UMAP ----
    print("\n" + "="*60)
    print("2. 计算UMAP")
    print("="*60)

    umap_coords = compute_umap(RNA_matrix)

    # ---- 3. 匈牙利匹配 ----
    print("\n" + "="*60)
    print("3. 匈牙利标签映射")
    print("="*60)

    true_aligned = np.array(true_label)[Node_Ids]
    acc, mapping = hungarian_mapping(true_aligned, pred_label)
    print(f"  精度: {acc:.4f}")

    for k in sorted(mapping.keys()):
        v = mapping[k]
        count = (pred_label == k).sum()
        mask = pred_label == k
        purity = (true_aligned[mask] == v).sum() / count * 100
        print(f"    Cluster {k:2d} ({count:5d} cells, {purity:5.1f}% pure) -> {v}")

    pred_mapped = np.full(n_cells, 'Unassigned', dtype=object)
    for i, nid in enumerate(Node_Ids):
        if i < len(pred_label):
            pred_mapped[nid] = mapping.get(pred_label[i], 'Unknown')

    color_map = build_color_map(set(true_label))
    print(f"\n  Unassigned: {(pred_mapped == 'Unassigned').sum()}/{n_cells}")

    # ---- 4. 稀有细胞类型统计 ----
    print("\n" + "="*60)
    print("4. 稀有细胞类型统计")
    print("="*60)

    true_arr = np.array(true_label)
    total = len(true_arr)
    type_counts = Counter(true_arr)
    for ct in sorted(type_counts.keys(), key=lambda x: type_counts[x]):
        count = type_counts[ct]
        pct = count / total * 100
        flag = " ★ RARE" if (pct < RARE_THRESHOLD * 100 and count >= 3) else ""
        print(f"  {ct:25s}  {count:6d}  ({pct:5.2f}%){flag}")

    # ---- 5. 生成稀有细胞图表 ----
    print("\n" + "="*60)
    print("5. 生成稀有细胞高亮图表")
    print("="*60)

    plot_rare_vs_all(umap_coords, true_arr, color_map,
                     os.path.join(SAVE_DIR, 'umap_rare_vs_all.png'))

    plot_rare_standalone(umap_coords, true_arr, color_map,
                         os.path.join(SAVE_DIR, 'umap_rare_standalone.png'))

    plot_rare_predicted(umap_coords, pred_mapped, Node_Ids, color_map,
                        os.path.join(SAVE_DIR, 'umap_rare_predicted.png'))

    print("\n" + "="*60)
    print(f"完成! 图表保存在: {os.path.abspath(SAVE_DIR)}")
    print("="*60)
