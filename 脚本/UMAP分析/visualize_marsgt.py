"""
MarsGT 可视化独立脚本
======================
用法:
    python visualize_marsgt.py --input_dir <原始数据目录> --output_dir <模型输出目录>

功能:
    1. 论文风格 UMAP (基于 RNA PCA, 与 Figure 2d 一致)
    2. 预测簇 UMAP
    3. Cell embedding UMAP (对比用)
    4. Fusion embedding UMAP (如果有)

可以单独修改此文件, 不影响训练代码。
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import anndata as ad
import scanpy as sc
import scipy.sparse as sp
from scipy.io import mmread
from scipy.optimize import linear_sum_assignment
from collections import Counter
import warnings
warnings.filterwarnings("ignore")


# ============================================================
# 核心工具函数
# ============================================================

def cluster_accuracy(y_true, y_pred):
    """匈牙利算法匹配, 返回 accuracy 和 pred->true 的映射"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    true_labels = np.unique(y_true)
    pred_labels = np.unique(y_pred)
    n_true = len(true_labels)
    n_pred = len(pred_labels)
    n_max = max(n_true, n_pred)
    
    cost_matrix = np.zeros((n_max, n_max))
    for i, t_label in enumerate(true_labels):
        for j, p_label in enumerate(pred_labels):
            cost_matrix[i, j] = -np.sum((y_true == t_label) & (y_pred == p_label))
    
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    mapping = {}
    for i, j in zip(row_ind, col_ind):
        if i < n_true and j < n_pred:
            mapping[pred_labels[j]] = true_labels[i]
    
    # 对于没有匹配到的预测簇, 分配给最相似的真实标签
    for p_label in pred_labels:
        if p_label not in mapping:
            # 找这个预测簇里最多的真实标签
            mask = y_pred == p_label
            if mask.sum() > 0:
                true_in_cluster = y_true[mask]
                most_common = Counter(true_in_cluster).most_common(1)[0][0]
                mapping[p_label] = most_common
    
    y_pred_mapped = np.array([mapping.get(p, str(p)) for p in y_pred])
    accuracy = np.mean(y_true == y_pred_mapped)
    return accuracy, mapping


def build_color_map(labels, cmap_name='tab20'):
    """为一组标签构建统一的颜色映射"""
    unique_labels = sorted(set(labels), key=str)
    if len(unique_labels) <= 20:
        cmap = plt.cm.get_cmap('tab20')
    else:
        # 超过20类, 拼接 tab20 + tab20b + tab20c
        colors_a = [plt.cm.tab20(i) for i in range(20)]
        colors_b = [plt.cm.tab20b(i) for i in range(20)]
        colors_c = [plt.cm.tab20c(i) for i in range(20)]
        all_colors = colors_a + colors_b + colors_c
        color_dict = {}
        for i, label in enumerate(unique_labels):
            color_dict[label] = all_colors[i % len(all_colors)]
        return color_dict
    
    color_dict = {}
    for i, label in enumerate(unique_labels):
        color_dict[label] = cmap(i / max(len(unique_labels) - 1, 1))
    return color_dict


def load_data(input_dir):
    """加载原始 MarsGT 输入数据"""
    print(f"  从 {input_dir} 加载数据...")
    
    with open(os.path.join(input_dir, 'sub_gene_cell.mtx'), 'rb') as f:
        rna_matrix = mmread(f).tocsr()
    with open(os.path.join(input_dir, 'sub_peak_cell.mtx'), 'rb') as f:
        atac_matrix = mmread(f).tocsr()
    gene_names_df = pd.read_csv(os.path.join(input_dir, 'Gene_names.tsv'), sep='\t', header=None)
    peak_names_df = pd.read_csv(os.path.join(input_dir, 'Peak_names.tsv'), sep='\t', header=None)
    
    n_genes = len(gene_names_df)
    n_peaks = len(peak_names_df)
    
    # 确保方向正确: genes x cells
    if rna_matrix.shape[0] != n_genes:
        if rna_matrix.shape[1] == n_genes:
            rna_matrix = rna_matrix.T.tocsr()
        else:
            if rna_matrix.shape[0] < rna_matrix.shape[1]:
                rna_matrix = rna_matrix.T.tocsr()
    
    if atac_matrix.shape[0] != n_peaks:
        if atac_matrix.shape[1] == n_peaks:
            atac_matrix = atac_matrix.T.tocsr()
        else:
            if atac_matrix.shape[0] < atac_matrix.shape[1]:
                atac_matrix = atac_matrix.T.tocsr()
    
    # 读标签
    true_label = None
    label_path = os.path.join(input_dir, 'sub_label.txt')
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
        true_label = np.array(lines)
    
    cell_num = rna_matrix.shape[1]
    print(f"  RNA: {rna_matrix.shape}, ATAC: {atac_matrix.shape}, cells: {cell_num}")
    if true_label is not None:
        print(f"  标签: {len(true_label)} cells, {len(set(true_label))} types")
    
    return rna_matrix, atac_matrix, true_label, cell_num


def load_results(output_dir):
    """加载 MarsGT 输出结果"""
    print(f"  从 {output_dir} 加载结果...")
    
    pred_label = np.load(os.path.join(output_dir, 'pred.npy'), allow_pickle=True)
    Node_Ids = np.load(os.path.join(output_dir, 'Node_Ids.npy'), allow_pickle=True)
    
    cell_embedding = None
    emb_path = os.path.join(output_dir, 'cell_embedding.npy')
    if os.path.exists(emb_path):
        cell_embedding = np.load(emb_path, allow_pickle=True)
    
    z_fusion = None
    fusion_path = os.path.join(output_dir, 'z_fusion.npy')
    if os.path.exists(fusion_path):
        z_fusion = np.load(fusion_path, allow_pickle=True)
    
    print(f"  pred_label: {len(pred_label)}, Node_Ids: {len(Node_Ids)}")
    print(f"  预测簇: {sorted(set(pred_label))}")
    if cell_embedding is not None:
        print(f"  cell_embedding: {cell_embedding.shape}")
    if z_fusion is not None:
        print(f"  z_fusion: {z_fusion.shape}")
    
    return pred_label, Node_Ids, cell_embedding, z_fusion


def compute_rna_umap(rna_matrix, n_top_genes=2000, n_pcs=50):
    """
    基于原始 RNA 数据计算 PCA -> UMAP (与论文一致)
    输入 rna_matrix: genes x cells 的稀疏矩阵
    返回 adata: 包含 UMAP 坐标的 AnnData
    """
    print("  计算 RNA PCA -> UMAP (论文方法)...")
    
    # 转为 cells x genes
    rna_t = rna_matrix.T
    if sp.issparse(rna_t):
        rna_t = rna_t.toarray()
    
    adata = ad.AnnData(rna_t.astype(np.float32))
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    
    # HVG 筛选
    n_genes_available = adata.shape[1]
    n_hvg = min(n_top_genes, n_genes_available)
    if n_hvg < n_genes_available:
        sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg)
        adata = adata[:, adata.var.highly_variable].copy()
    
    sc.pp.scale(adata, max_value=10)
    n_comps = min(n_pcs, adata.shape[0] - 1, adata.shape[1] - 1)
    sc.tl.pca(adata, n_comps=n_comps)
    sc.pp.neighbors(adata, n_pcs=n_comps)
    sc.tl.umap(adata)
    
    print(f"  UMAP 计算完成, shape: {adata.obsm['X_umap'].shape}")
    return adata


# ============================================================
# 绘图函数
# ============================================================

def plot_paper_style_umap(adata, true_label, pred_label, Node_Ids, 
                          cell_num, save_path, rare_threshold=0.03):
    """
    论文 Figure 2d 风格:
    - 左图: 全部细胞, 用 true_label 着色
    - 右图: 全部细胞, 用匈牙利匹配后的 pred_label 着色, 未预测的细胞用灰色
    - 使用相同的颜色方案
    """
    print("  绘制论文风格 UMAP...")
    
    # 对齐标签
    true_label_aligned = np.array(true_label)[Node_Ids]
    acc, mapping = cluster_accuracy(true_label_aligned, pred_label)
    print(f"    匈牙利匹配准确率: {acc:.4f}")
    print(f"    映射: {mapping}")
    
    # 映射预测标签到真实标签名称
    pred_mapped = np.array([mapping.get(p, 'Unknown') for p in pred_label])
    
    # 构建全局标签 (所有细胞)
    true_labels_all = np.array(true_label, dtype=object)
    
    # 预测标签映射到全部细胞
    pred_mapped_all = np.array(['Unassigned'] * cell_num, dtype=object)
    for i, node_id in enumerate(Node_Ids):
        if i < len(pred_mapped):
            pred_mapped_all[node_id] = pred_mapped[i]
    
    # 统一颜色方案: 基于真实标签的所有类型
    all_true_types = sorted(set(true_label))
    color_map = build_color_map(all_true_types)
    
    # Unassigned 用浅灰色
    color_map['Unassigned'] = (0.85, 0.85, 0.85, 0.3)
    color_map['Unknown'] = (0.7, 0.7, 0.7, 0.5)
    
    umap_coords = adata.obsm['X_umap']
    
    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    
    # === 左图: 真实标签 ===
    ax = axes[0]
    # 先画所有点为灰色底
    ax.scatter(umap_coords[:, 0], umap_coords[:, 1], c='lightgray', s=3, alpha=0.1)
    
    # 按标签类型画, 稀有类型最后画(在最上层)
    label_counts = Counter(true_labels_all)
    total = len(true_labels_all)
    
    # 分为普通类型和稀有类型
    common_types = []
    rare_types = []
    for t in all_true_types:
        if label_counts[t] / total < rare_threshold:
            rare_types.append(t)
        else:
            common_types.append(t)
    
    # 先画普通类型, 再画稀有类型
    for label in common_types + rare_types:
        mask = true_labels_all == label
        color = color_map[label]
        s = 8 if label in rare_types else 5
        ax.scatter(umap_coords[mask, 0], umap_coords[mask, 1],
                   c=[color], s=s, alpha=0.8, label=label)
    
    ax.set_title('Original Labels', fontsize=16, fontweight='bold')
    ax.set_xlabel('UMAP-1', fontsize=12)
    ax.set_ylabel('UMAP-2', fontsize=12)
    
    # 图例放右侧
    handles, labels_leg = ax.get_legend_handles_labels()
    ax.legend(handles, labels_leg, loc='center left', bbox_to_anchor=(1.02, 0.5),
              fontsize=8, markerscale=2, frameon=True, ncol=1)
    
    # === 右图: 预测标签 (映射后) ===
    ax = axes[1]
    ax.scatter(umap_coords[:, 0], umap_coords[:, 1], c='lightgray', s=3, alpha=0.1)
    
    # 获取预测中出现的真实标签类型(不含 Unassigned)
    pred_types = sorted(set(pred_mapped_all) - {'Unassigned', 'Unknown'}, key=str)
    
    # 先画 Unassigned (灰色, 底层)
    mask_unassigned = pred_mapped_all == 'Unassigned'
    if mask_unassigned.sum() > 0:
        ax.scatter(umap_coords[mask_unassigned, 0], umap_coords[mask_unassigned, 1],
                   c=[(0.85, 0.85, 0.85, 0.3)], s=2, label='Unassigned')
    
    # 再画预测到的类型
    for label in pred_types:
        mask = pred_mapped_all == label
        if mask.sum() == 0:
            continue
        color = color_map.get(label, (0.5, 0.5, 0.5, 1.0))
        s = 8 if label in rare_types else 5
        ax.scatter(umap_coords[mask, 0], umap_coords[mask, 1],
                   c=[color], s=s, alpha=0.8, label=label)
    
    ax.set_title('MarsGT Predicted Labels', fontsize=16, fontweight='bold')
    ax.set_xlabel('UMAP-1', fontsize=12)
    ax.set_ylabel('UMAP-2', fontsize=12)
    
    handles, labels_leg = ax.get_legend_handles_labels()
    ax.legend(handles, labels_leg, loc='center left', bbox_to_anchor=(1.02, 0.5),
              fontsize=8, markerscale=2, frameon=True, ncol=1)
    
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    已保存: {save_path}")


def plot_pred_clusters_umap(adata, pred_label, Node_Ids, cell_num, save_path):
    """
    预测簇编号 UMAP (不做匈牙利匹配, 直接用簇号着色)
    """
    print("  绘制预测簇 UMAP...")
    
    umap_coords = adata.obsm['X_umap']
    
    # 映射到全部细胞
    pred_full = np.array(['Unassigned'] * cell_num, dtype=object)
    for i, node_id in enumerate(Node_Ids):
        if i < len(pred_label):
            pred_full[node_id] = str(pred_label[i])
    
    cluster_ids = sorted(set(pred_full) - {'Unassigned'}, key=lambda x: int(x) if x.isdigit() else x)
    color_map = build_color_map(cluster_ids)
    color_map['Unassigned'] = (0.85, 0.85, 0.85, 0.3)
    
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    
    # 先画 Unassigned
    mask = pred_full == 'Unassigned'
    if mask.sum() > 0:
        ax.scatter(umap_coords[mask, 0], umap_coords[mask, 1],
                   c=[(0.85, 0.85, 0.85, 0.3)], s=2)
    
    for cid in cluster_ids:
        mask = pred_full == cid
        if mask.sum() == 0:
            continue
        ax.scatter(umap_coords[mask, 0], umap_coords[mask, 1],
                   c=[color_map[cid]], s=5, alpha=0.8, label=f'Cluster {cid}')
    
    ax.set_title('MarsGT Predicted Clusters', fontsize=16, fontweight='bold')
    ax.set_xlabel('UMAP-1', fontsize=12)
    ax.set_ylabel('UMAP-2', fontsize=12)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
              fontsize=9, markerscale=2, frameon=True)
    
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    已保存: {save_path}")


def plot_embedding_umap(embedding, true_labels, pred_labels, save_path, title_prefix='Embedding'):
    """
    基于 cell_embedding 或 z_fusion 的 UMAP
    注意: 这里只有 Node_Ids 对应的细胞
    """
    print(f"  绘制 {title_prefix} UMAP...")
    
    if embedding is None:
        print(f"    跳过: {title_prefix} 为空")
        return
    
    adata_emb = ad.AnnData(embedding.astype(np.float32))
    
    n_comps = min(30, embedding.shape[0] - 1, embedding.shape[1] - 1)
    if embedding.shape[1] > n_comps:
        sc.tl.pca(adata_emb, n_comps=n_comps)
        sc.pp.neighbors(adata_emb, n_pcs=n_comps)
    else:
        sc.pp.neighbors(adata_emb, use_rep='X')
    sc.tl.umap(adata_emb)
    
    # 匈牙利匹配
    acc, mapping = cluster_accuracy(true_labels, pred_labels)
    pred_mapped = np.array([mapping.get(p, 'Unknown') for p in pred_labels])
    
    adata_emb.obs['true_label'] = pd.Categorical(true_labels)
    adata_emb.obs['pred_mapped'] = pd.Categorical(pred_mapped)
    
    # 统一颜色
    all_types = sorted(set(true_labels) | set(pred_mapped))
    color_map = build_color_map(all_types)
    
    umap_coords = adata_emb.obsm['X_umap']
    
    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    
    for ax, labels, title in [
        (axes[0], true_labels, f'{title_prefix} - True Labels'),
        (axes[1], pred_mapped, f'{title_prefix} - Predicted (Mapped)')
    ]:
        for label in sorted(set(labels), key=str):
            mask = np.array(labels) == label
            if mask.sum() == 0:
                continue
            ax.scatter(umap_coords[mask, 0], umap_coords[mask, 1],
                       c=[color_map.get(label, (0.5, 0.5, 0.5))], s=5, alpha=0.8, label=label)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('UMAP-1', fontsize=12)
        ax.set_ylabel('UMAP-2', fontsize=12)
        ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
                  fontsize=8, markerscale=2, frameon=True)
    
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    已保存: {save_path}")


def plot_only_predicted_cells_umap(adata_full, true_label, pred_label, Node_Ids, 
                                    save_path, rare_threshold=0.03):
    """
    只画被预测的细胞 (Node_Ids 中的), 不画 Unassigned
    更接近论文的效果 (论文中 MarsGT 输出覆盖了大部分细胞)
    """
    print("  绘制仅预测细胞的 UMAP...")
    
    umap_coords = adata_full.obsm['X_umap']
    
    # 对齐
    true_label_aligned = np.array(true_label)[Node_Ids]
    acc, mapping = cluster_accuracy(true_label_aligned, pred_label)
    pred_mapped = np.array([mapping.get(p, 'Unknown') for p in pred_label])
    
    # 只取 Node_Ids 对应的 UMAP 坐标
    umap_subset = umap_coords[Node_Ids]
    
    # 颜色方案
    all_types = sorted(set(true_label))
    color_map = build_color_map(all_types)
    
    label_counts = Counter(true_label_aligned)
    total = len(true_label_aligned)
    rare_types = [t for t, c in label_counts.items() if c / total < rare_threshold]
    
    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    
    # 左: 真实标签 (只画 Node_Ids 中的细胞)
    ax = axes[0]
    for label in sorted(set(true_label_aligned), key=str):
        mask = true_label_aligned == label
        color = color_map.get(label, (0.5, 0.5, 0.5))
        s = 8 if label in rare_types else 5
        ax.scatter(umap_subset[mask, 0], umap_subset[mask, 1],
                   c=[color], s=s, alpha=0.8, label=label)
    ax.set_title('Original Labels', fontsize=16, fontweight='bold')
    ax.set_xlabel('UMAP-1', fontsize=12)
    ax.set_ylabel('UMAP-2', fontsize=12)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
              fontsize=8, markerscale=2, frameon=True, ncol=1)
    
    # 右: 预测标签 (映射后)
    ax = axes[1]
    for label in sorted(set(pred_mapped), key=str):
        if label in ('Unknown',):
            continue
        mask = pred_mapped == label
        color = color_map.get(label, (0.5, 0.5, 0.5))
        s = 8 if label in rare_types else 5
        ax.scatter(umap_subset[mask, 0], umap_subset[mask, 1],
                   c=[color], s=s, alpha=0.8, label=label)
    ax.set_title('MarsGT Predicted Labels', fontsize=16, fontweight='bold')
    ax.set_xlabel('UMAP-1', fontsize=12)
    ax.set_ylabel('UMAP-2', fontsize=12)
    ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5),
              fontsize=8, markerscale=2, frameon=True, ncol=1)
    
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    已保存: {save_path}")


def plot_rare_cell_highlight(adata, true_label, pred_label, Node_Ids, 
                              cell_num, save_path, rare_threshold=0.03):
    """
    稀有细胞高亮图: 用椭圆或特殊标记圈出稀有细胞群
    类似论文中用紫色/橙色椭圆标注 <1% 和 <3% 的群体
    """
    print("  绘制稀有细胞高亮 UMAP...")
    
    umap_coords = adata.obsm['X_umap']
    
    label_counts = Counter(true_label)
    total = len(true_label)
    
    rare_1pct = [t for t, c in label_counts.items() if c / total < 0.01]
    rare_3pct = [t for t, c in label_counts.items() if 0.01 <= c / total < 0.03]
    
    print(f"    <1% 稀有类型: {rare_1pct}")
    print(f"    1%-3% 稀有类型: {rare_3pct}")
    
    all_types = sorted(set(true_label))
    color_map = build_color_map(all_types)
    
    fig, ax = plt.subplots(1, 1, figsize=(14, 12))
    
    # 画所有细胞
    for label in all_types:
        mask = np.array(true_label) == label
        color = color_map[label]
        ax.scatter(umap_coords[mask, 0], umap_coords[mask, 1],
                   c=[color], s=5, alpha=0.7, label=f'{label} ({label_counts[label]}, {label_counts[label]/total*100:.1f}%)')
    
    # 用椭圆圈出稀有群体
    from matplotlib.patches import Ellipse
    
    for rare_list, ellipse_color, threshold_label in [
        (rare_1pct, 'purple', '<1% rare'),
        (rare_3pct, 'orange', '1-3% rare')
    ]:
        for label in rare_list:
            mask = np.array(true_label) == label
            coords = umap_coords[mask]
            if len(coords) < 3:
                continue
            center = coords.mean(axis=0)
            std = coords.std(axis=0)
            width = max(std[0] * 4, 1.5)
            height = max(std[1] * 4, 1.5)
            ellipse = Ellipse(center, width, height, 
                              fill=False, edgecolor=ellipse_color, 
                              linewidth=2, linestyle='--', alpha=0.8)
            ax.add_patch(ellipse)
    
    # 添加图例说明
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='purple', 
               markersize=0, label=f'Purple ellipse: <1% population'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='orange', 
               markersize=0, label=f'Orange ellipse: 1-3% population'),
    ]
    
    ax.set_title('Cell Types with Rare Population Highlights', fontsize=16, fontweight='bold')
    ax.set_xlabel('UMAP-1', fontsize=12)
    ax.set_ylabel('UMAP-2', fontsize=12)
    
    # 主图例
    handles, labels_leg = ax.get_legend_handles_labels()
    ax.legend(handles, labels_leg, loc='center left', bbox_to_anchor=(1.02, 0.5),
              fontsize=7, markerscale=2, frameon=True, ncol=1)
    
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    已保存: {save_path}")


def plot_metrics_bar(true_label_aligned, pred_label, save_path, rare_threshold=0.03):
    """每种细胞类型的 F1/Precision/Recall 柱状图"""
    print("  绘制细胞类型指标柱状图...")
    
    from sklearn.metrics import f1_score, precision_score, recall_score
    
    acc, mapping = cluster_accuracy(true_label_aligned, pred_label)
    pred_mapped = np.array([mapping.get(p, 'Unknown') for p in pred_label])
    
    label_counts = Counter(true_label_aligned)
    total = len(true_label_aligned)
    all_labels = sorted(label_counts.keys(), key=str)
    
    f1s, precs, recs, names = [], [], [], []
    for label in all_labels:
        y_true_bin = (true_label_aligned == label).astype(int)
        y_pred_bin = (pred_mapped == label).astype(int)
        f1s.append(f1_score(y_true_bin, y_pred_bin, zero_division=0))
        precs.append(precision_score(y_true_bin, y_pred_bin, zero_division=0))
        recs.append(recall_score(y_true_bin, y_pred_bin, zero_division=0))
        ratio = label_counts[label] / total * 100
        star = ' *' if ratio < rare_threshold * 100 else ''
        names.append(f'{label}{star} ({ratio:.1f}%)')
    
    x = np.arange(len(names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(max(16, len(names) * 0.8), 8))
    ax.bar(x - width, f1s, width, label='F1', color='steelblue')
    ax.bar(x, precs, width, label='Precision', color='coral')
    ax.bar(x + width, recs, width, label='Recall', color='mediumseagreen')
    
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=9)
    ax.set_ylabel('Score')
    ax.set_title(f'Per Cell Type Metrics (Accuracy: {acc:.4f})', fontsize=14)
    ax.legend()
    ax.set_ylim(0, 1.05)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"    已保存: {save_path}")


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='MarsGT 可视化独立脚本')
    project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    parser.add_argument('--input_dir', type=str, default=os.path.join(project_dir, '数据集'),
                        help='原始数据目录 (含 sub_gene_cell.mtx 等)')
    parser.add_argument('--output_dir', type=str, default=os.path.join(project_dir, '数据集'),
                        help='模型输出目录 (含 pred.npy, Node_Ids.npy 等)')
    parser.add_argument('--save_dir', type=str, default=os.path.join(project_dir, 'UMAP图片'),
                        help='图片保存目录 (默认同 output_dir)')
    parser.add_argument('--rare_threshold', type=float, default=0.03,
                        help='稀有细胞阈值 (默认 0.03)')
    parser.add_argument('--n_top_genes', type=int, default=2000,
                        help='HVG 数量 (默认 2000)')
    parser.add_argument('--skip_embedding', action='store_true',
                        help='跳过 cell_embedding 的 UMAP')
    parser.add_argument('--skip_fusion', action='store_true',
                        help='跳过 z_fusion 的 UMAP')
    
    args = parser.parse_args()
    
    save_dir = args.save_dir or args.output_dir
    os.makedirs(save_dir, exist_ok=True)
    
    print("=" * 60)
    print("MarsGT 可视化脚本")
    print("=" * 60)
    
    # 加载数据
    rna_matrix, atac_matrix, true_label, cell_num = load_data(args.input_dir)
    pred_label, Node_Ids, cell_embedding, z_fusion = load_results(args.output_dir)
    
    if true_label is None:
        print("错误: 没有真实标签, 无法生成对比图")
        return
    
    true_label_aligned = np.array(true_label)[Node_Ids]
    
    # 计算 RNA UMAP (核心, 所有图共用)
    print("\n" + "=" * 60)
    print("Step 1: 计算 RNA PCA -> UMAP")
    print("=" * 60)
    adata = compute_rna_umap(rna_matrix, n_top_genes=args.n_top_genes)
    
    # 图1: 论文风格 (所有细胞, 含 Unassigned)
    print("\n" + "=" * 60)
    print("Step 2: 论文风格 UMAP (全部细胞)")
    print("=" * 60)
    plot_paper_style_umap(
        adata, true_label, pred_label, Node_Ids, cell_num,
        save_path=os.path.join(save_dir, 'umap_paper_style.png'),
        rare_threshold=args.rare_threshold
    )
    
    # 图2: 仅预测细胞 (不含 Unassigned, 更干净)
    print("\n" + "=" * 60)
    print("Step 3: 仅预测细胞 UMAP")
    print("=" * 60)
    plot_only_predicted_cells_umap(
        adata, true_label, pred_label, Node_Ids,
        save_path=os.path.join(save_dir, 'umap_predicted_only.png'),
        rare_threshold=args.rare_threshold
    )
    
    # 图3: 预测簇编号
    print("\n" + "=" * 60)
    print("Step 4: 预测簇编号 UMAP")
    print("=" * 60)
    plot_pred_clusters_umap(
        adata, pred_label, Node_Ids, cell_num,
        save_path=os.path.join(save_dir, 'umap_pred_clusters.png')
    )
    
    # 图4: 稀有细胞高亮
    print("\n" + "=" * 60)
    print("Step 5: 稀有细胞高亮 UMAP")
    print("=" * 60)
    plot_rare_cell_highlight(
        adata, true_label, pred_label, Node_Ids, cell_num,
        save_path=os.path.join(save_dir, 'umap_rare_highlight.png'),
        rare_threshold=args.rare_threshold
    )
    
    # 图5: 每类指标柱状图
    print("\n" + "=" * 60)
    print("Step 6: 细胞类型指标柱状图")
    print("=" * 60)
    plot_metrics_bar(
        true_label_aligned, pred_label,
        save_path=os.path.join(save_dir, 'metrics_per_type.png'),
        rare_threshold=args.rare_threshold
    )
    
    # 图6: Cell embedding UMAP (可选)
    if not args.skip_embedding and cell_embedding is not None:
        print("\n" + "=" * 60)
        print("Step 7: Cell Embedding UMAP")
        print("=" * 60)
        plot_embedding_umap(
            cell_embedding, true_label_aligned, pred_label,
            save_path=os.path.join(save_dir, 'umap_cell_embedding.png'),
            title_prefix='Cell Embedding'
        )
    
    # 图7: Fusion embedding UMAP (可选)
    if not args.skip_fusion and z_fusion is not None:
        print("\n" + "=" * 60)
        print("Step 8: Fusion Embedding UMAP")
        print("=" * 60)
        plot_embedding_umap(
            z_fusion, true_label_aligned, pred_label,
            save_path=os.path.join(save_dir, 'umap_fusion_embedding.png'),
            title_prefix='Fusion Embedding'
        )
    
    print("\n" + "=" * 60)
    print(f"完成! 所有图片保存在: {os.path.abspath(save_dir)}")
    print("=" * 60)


if __name__ == '__main__':
    main()
