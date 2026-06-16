# -*- coding: utf-8 -*-
"""
Single-cell marker gene heatmap.

The script reads the single-cell expression matrix from ``数据集``,
selects marker genes for each cell cluster, and saves organized outputs under
``单细胞Marker热图结果``.
"""

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io as sio
import seaborn as sns
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from scipy.stats import ttest_ind

warnings.filterwarnings("ignore")


# ====================== Path settings ======================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
DATA_DIR = os.path.join(PROJECT_DIR, "数据集")
OUT_DIR = os.path.join(PROJECT_DIR, "单细胞Marker热图结果")
FIG_DIR = os.path.join(OUT_DIR, "图片")
TABLE_DIR = os.path.join(OUT_DIR, "表格")

for path in (OUT_DIR, FIG_DIR, TABLE_DIR):
    os.makedirs(path, exist_ok=True)


# ====================== Analysis settings ======================
N_TOP_PER_CLUSTER = 2
FINAL_TOP_N = 20
N_CANDIDATE = 100
MIN_LOG2FC = 0


# ====================== Figure settings ======================
FIGSIZE = (8.6, 8.2)  # compact, but not overly narrow
DPI = 300
HEATMAP_NAME = "SC_Marker_Heatmap_compact.png"
HEATMAP_PDF_NAME = "SC_Marker_Heatmap_compact.pdf"
MARKER_TABLE_NAME = "SC_Top20_MarkerGenes.csv"

sns.set_theme(style="white", context="paper", font_scale=0.95)
plt.rcParams["axes.facecolor"] = "white"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

GENE_CMAP = sns.blend_palette(["#2F6F9F", "#F7F7F4", "#C73E3A"], as_cmap=True)

# Display-only contrast settings. These do not change the saved marker table or
# original expression matrix; they only make the heatmap less overwhelmingly blue.
LOW_PERCENTILE = 5
HIGH_PERCENTILE = 92
DISPLAY_GAMMA = 0.55


def load_data():
    """Load expression matrix, gene names, and cell labels."""
    print("Reading single-cell expression matrix...")
    with open(os.path.join(DATA_DIR, "sub_gene_cell.mtx"), "rb") as f:
        expr_mat = sio.mmread(f)
    expr_csr = expr_mat.tocsr()
    n_genes, n_cells = expr_csr.shape
    print(f"Matrix shape: {n_genes} genes x {n_cells} cells")

    print("Reading gene names...")
    with open(os.path.join(DATA_DIR, "Gene_names.tsv"), "r", encoding="utf-8") as f:
        gene_names = [line.strip() for line in f]
    gene_names = gene_names[:n_genes]

    print("Reading cell labels...")
    with open(os.path.join(DATA_DIR, "sub_label.txt"), "r", encoding="utf-8") as f:
        cell_labels = [line.strip() for line in f]
    cell_labels = cell_labels[:n_cells]

    return expr_csr, gene_names, np.array(cell_labels)


def find_marker_genes(expr_csr, gene_names, labels_arr):
    """Select top marker candidates for each cluster."""
    unique_clusters = np.unique(labels_arr)
    selected_records = []

    print("\n" + "=" * 80)
    print(f"Finding marker genes: top {N_TOP_PER_CLUSTER} genes per cluster")
    print("=" * 80)

    for cluster in unique_clusters:
        cluster_idx = np.where(labels_arr == cluster)[0]
        other_idx = np.where(labels_arr != cluster)[0]
        n_cluster, n_other = len(cluster_idx), len(other_idx)

        print(f"\nCluster [{cluster}] | cells: {n_cluster} vs {n_other}")

        mean_cluster = expr_csr[:, cluster_idx].mean(axis=1).A1
        mean_other = expr_csr[:, other_idx].mean(axis=1).A1
        log2fc = np.log2((mean_cluster + 1e-8) / (mean_other + 1e-8))

        candidate_order = np.argsort(-log2fc)
        candidate_genes = candidate_order[:N_CANDIDATE]

        pvals = []
        for gene_idx in candidate_genes:
            vec_cluster = expr_csr[gene_idx, cluster_idx].toarray().ravel()
            vec_other = expr_csr[gene_idx, other_idx].toarray().ravel()
            if np.std(vec_cluster) == 0 and np.std(vec_other) == 0:
                pvals.append(1.0)
            else:
                _, p_value = ttest_ind(vec_cluster, vec_other, equal_var=False)
                pvals.append(p_value)

        pvals = np.array(pvals)
        scores = -np.log10(pvals + 1e-10) * np.abs(log2fc[candidate_genes])

        cluster_df = pd.DataFrame(
            {
                "gene": [gene_names[i] for i in candidate_genes],
                "cluster": cluster,
                "mean_cluster": mean_cluster[candidate_genes],
                "mean_other": mean_other[candidate_genes],
                "log2fc": log2fc[candidate_genes],
                "p_value": pvals,
                "score": scores,
            }
        ).sort_values("score", ascending=False)

        top_df = cluster_df.head(N_TOP_PER_CLUSTER)
        for _, row in top_df.iterrows():
            print(
                f"  {row['gene']:20s} | log2FC={row['log2fc']:7.3f} "
                f"| p={row['p_value']:.2e} | score={row['score']:.3f}"
            )
            selected_records.append(row.to_dict())

    return pd.DataFrame(selected_records), unique_clusters


def dedup_and_select(selected_df, unique_clusters):
    """Deduplicate genes and order them by cluster for a cleaner heatmap."""
    selected_df = (
        selected_df.sort_values("score", ascending=False)
        .drop_duplicates(subset=["gene"], keep="first")
        .query("log2fc > @MIN_LOG2FC")
        .head(FINAL_TOP_N)
        .copy()
    )

    cluster_order = {cluster: i for i, cluster in enumerate(unique_clusters)}
    selected_df["cluster_order"] = selected_df["cluster"].map(cluster_order)
    final_df = selected_df.sort_values(
        ["cluster_order", "score"], ascending=[True, False]
    ).reset_index(drop=True)
    final_df["plot_order"] = np.arange(1, len(final_df) + 1)

    print("\n" + "=" * 80)
    print(f"Final marker genes for plotting: {len(final_df)}")
    print("=" * 80)
    for _, row in final_df.iterrows():
        print(
            f"{int(row['plot_order']):2d}. {row['gene']:20s} | "
            f"cluster={row['cluster']:15s} | score={row['score']:.3f}"
        )

    return final_df.drop(columns=["cluster_order"])


def normalize_by_gene(heat_mat):
    """Normalize each gene and boost contrast for display."""
    log_mat = np.log1p(heat_mat)
    row_low = np.percentile(log_mat, LOW_PERCENTILE, axis=1, keepdims=True)
    row_high = np.percentile(log_mat, HIGH_PERCENTILE, axis=1, keepdims=True)
    denom = np.where(row_high - row_low == 0, 1, row_high - row_low)
    norm_mat = np.clip((log_mat - row_low) / denom, 0, 1)
    return np.power(norm_mat, DISPLAY_GAMMA)


def get_cluster_boundaries(sorted_labels, unique_clusters):
    """Return cluster boundary positions and label center positions."""
    boundaries = []
    centers = []
    start = 0
    for cluster in unique_clusters:
        count = int(np.sum(sorted_labels == cluster))
        if count == 0:
            continue
        end = start + count
        boundaries.append(end)
        centers.append((start + end) / 2)
        start = end
    return boundaries, centers


def plot_heatmap(expr_csr, gene_names, labels_arr, final_df, unique_clusters):
    selected_genes = final_df["gene"].tolist()
    gene_to_idx = {gene: i for i, gene in enumerate(gene_names)}

    print("\nBuilding heatmap matrix...")
    heat_mat = np.vstack(
        [expr_csr[gene_to_idx[gene], :].toarray().ravel() for gene in selected_genes]
    )

    sorted_idx = np.concatenate([np.where(labels_arr == c)[0] for c in unique_clusters])
    sorted_labels = labels_arr[sorted_idx]
    heat_mat_norm = normalize_by_gene(heat_mat[:, sorted_idx])

    cluster_colors = sns.color_palette("tab20", n_colors=len(unique_clusters))
    color_map = dict(zip(unique_clusters, cluster_colors))
    color_strip = np.array([color_map[label] for label in sorted_labels]).reshape(1, -1, 3)

    boundaries, centers = get_cluster_boundaries(sorted_labels, unique_clusters)
    legend_elements = [
        Patch(facecolor=color_map[cluster], edgecolor="white", label=str(cluster))
        for cluster in unique_clusters
    ]

    print("Drawing compact heatmap...")
    fig = plt.figure(figsize=FIGSIZE, dpi=DPI)
    gs = GridSpec(
        nrows=2,
        ncols=2,
        width_ratios=[1, 0.035],
        height_ratios=[0.035, 1],
        wspace=0.04,
        hspace=0.02,
        figure=fig,
    )

    ax_strip = fig.add_subplot(gs[0, 0])
    ax_heatmap = fig.add_subplot(gs[1, 0])
    cax = fig.add_subplot(gs[1, 1])

    ax_strip.imshow(color_strip, aspect="auto")
    ax_strip.set_xticks([])
    ax_strip.set_yticks([])
    for spine in ax_strip.spines.values():
        spine.set_visible(False)

    sns.heatmap(
        heat_mat_norm,
        ax=ax_heatmap,
        cmap=GENE_CMAP,
        vmin=0,
        vmax=1,
        xticklabels=False,
        yticklabels=selected_genes,
        cbar=True,
        cbar_ax=cax,
        cbar_kws={"label": "Normalized expression"},
        linewidths=0,
    )

    ax_heatmap.set_xlabel("")
    ax_heatmap.set_ylabel("")
    ax_heatmap.tick_params(axis="y", labelsize=9, length=0)
    ax_heatmap.set_yticklabels(ax_heatmap.get_yticklabels(), rotation=0)

    for boundary in boundaries[:-1]:
        ax_strip.axvline(boundary - 0.5, color="white", lw=0.7)
        ax_heatmap.axvline(boundary, color="white", lw=0.55)

    ax_strip.set_xlim(ax_heatmap.get_xlim())
    cax.tick_params(labelsize=8, length=2)
    cax.set_ylabel("Normalized expression", fontsize=9, labelpad=8)

    fig.suptitle("Single-Cell Marker Genes Heatmap", y=0.975, fontsize=12)
    fig.legend(
        handles=legend_elements,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=min(len(unique_clusters), 6),
        frameon=False,
        fontsize=7.5,
        handlelength=1.0,
        columnspacing=0.9,
    )

    fig.subplots_adjust(left=0.10, right=0.86, top=0.93, bottom=0.13)

    png_path = os.path.join(FIG_DIR, HEATMAP_NAME)
    pdf_path = os.path.join(FIG_DIR, HEATMAP_PDF_NAME)
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Heatmap saved to: {png_path}")
    print(f"PDF saved to: {pdf_path}")


if __name__ == "__main__":
    expr_csr, gene_names, labels_arr = load_data()
    selected_df, unique_clusters = find_marker_genes(expr_csr, gene_names, labels_arr)
    final_df = dedup_and_select(selected_df, unique_clusters)

    table_path = os.path.join(TABLE_DIR, MARKER_TABLE_NAME)
    final_df.to_csv(table_path, index=False, encoding="utf-8-sig")
    print(f"\nMarker table saved to: {table_path}")

    plot_heatmap(expr_csr, gene_names, labels_arr, final_df, unique_clusters)

    print(f"\nDone. All results are saved under: {OUT_DIR}")
