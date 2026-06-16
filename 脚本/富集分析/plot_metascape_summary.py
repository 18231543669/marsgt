# -*- coding: utf-8 -*-
"""
绘制 Metascape 汇总图
- 合并所有簇的 GO Biological Processes 结果
- 生成一张汇总柱状图
"""

import os
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ====================== 配置 ======================
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
METASCAPE_EXCEL = os.path.join(BASE_DIR, "富集分析输入与结果", "metascape_result.tyffnh9dr (1).xlsx")
OUT_DIR = os.path.join(BASE_DIR, "富集分析图片")
os.makedirs(OUT_DIR, exist_ok=True)
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# 每个簇取 Top N
TOP_N_PER_GROUP = 5

# 簇名映射
CLUSTER_NAMES = {
    1: "B1 B",
    2: "CD16+ Mono",
    3: "HSC",
    4: "ILC",
    5: "Lymph prog",
    6: "MK/E prog",
    7: "Normoblast",
    8: "Plasma cell",
    9: "Proerythroblast",
    10: "cDC2",
}

# 颜色映射（每个簇一个颜色）
CLUSTER_COLORS = {
    "B1 B": "#E41A1C",
    "CD16+ Mono": "#377EB8",
    "HSC": "#4DAF4A",
    "ILC": "#984EA3",
    "Lymph prog": "#FF7F00",
    "MK/E prog": "#FFFF33",
    "Normoblast": "#A65628",
    "Plasma cell": "#F781BF",
    "Proerythroblast": "#999999",
    "cDC2": "#66C2A5",
}


def plot_summary_go_barplot():
    """绘制汇总 GO 柱状图"""
    df = pd.read_excel(METASCAPE_EXCEL, sheet_name="Enrichment")

    # 提取 Group 编号
    df["GroupNum"] = df["GroupID"].str.extract(r'(\d+)').astype(int)

    # 只取 GO Biological Processes 和 Member 行
    go_df = df[
        (df["Category"] == "GO Biological Processes") &
        (df["GroupID"].str.contains("Member", na=False))
    ].copy()

    # 提取 Count
    go_df["Count"] = go_df["InTerm_InList"].astype(str).apply(
        lambda x: int(x.split("/")[0]) if "/" in x else 0
    )

    # 添加簇名
    go_df["Cluster"] = go_df["GroupNum"].map(CLUSTER_NAMES)

    # 过滤掉不在映射中的 Group（如 Group 11-20）
    go_df = go_df[go_df["Cluster"].notna()]

    # 每个簇取 Top N
    top_records = []
    for g in sorted(go_df["GroupNum"].unique()):
        group_df = go_df[go_df["GroupNum"] == g]
        if len(group_df) == 0:
            continue
        top = group_df.nlargest(TOP_N_PER_GROUP, "LogP")
        top_records.append(top)

    if not top_records:
        print("❌ 没有 GO 数据")
        return

    plot_df = pd.concat(top_records, ignore_index=True)
    plot_df = plot_df.sort_values(["Cluster", "LogP"], ascending=[True, False])

    # 创建标签：GO Description (Cluster)
    plot_df["Label"] = plot_df["Description"] + " (" + plot_df["Cluster"] + ")"

    # 绘图
    fig, ax = plt.subplots(figsize=(12, max(8, len(plot_df) * 0.35)))

    colors = [CLUSTER_COLORS.get(c, "gray") for c in plot_df["Cluster"]]

    bars = ax.barh(
        range(len(plot_df)),
        plot_df["Count"].values,
        color=colors,
        edgecolor="white",
        height=0.7
    )

    # Y轴标签
    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df["Label"].values, fontsize=8)
    ax.invert_yaxis()

    # X轴
    ax.set_xlabel("Count", fontsize=12)
    ax.set_title("GO Biological Processes Enrichment Summary\n(Top 5 per cluster)",
                 fontsize=14, fontweight="bold")

    # 网格线
    ax.xaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    # 图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=CLUSTER_NAMES.get(c, "gray"), label=c)
        for c in plot_df["Cluster"].unique()
    ]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True, fontsize=8)

    # 去除边框
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f"GO_Summary_AllClusters_{RUN_TIMESTAMP}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ 汇总 GO 柱状图已保存: {out_path}")


def plot_summary_go_by_cluster():
    """
    按簇分面绘制 GO 富集柱状图
    每个簇一个小图，拼成一张大图
    """
    df = pd.read_excel(METASCAPE_EXCEL, sheet_name="Enrichment")
    df["GroupNum"] = df["GroupID"].str.extract(r'(\d+)').astype(int)
    go_df = df[
        (df["Category"] == "GO Biological Processes") &
        (df["GroupID"].str.contains("Member", na=False))
    ].copy()
    go_df["Count"] = go_df["InTerm_InList"].astype(str).apply(
        lambda x: int(x.split("/")[0]) if "/" in x else 0
    )
    go_df["Cluster"] = go_df["GroupNum"].map(CLUSTER_NAMES)

    # 过滤掉不在映射中的 Group
    go_df = go_df[go_df["Cluster"].notna()]

    # 只保留前10个簇
    valid_groups = [g for g in range(1, 11) if g in go_df["GroupNum"].values]
    n_groups = len(valid_groups)

    if n_groups == 0:
        print("❌ 没有有效数据")
        return

    # 分面布局
    ncols = 2
    nrows = (n_groups + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 5))
    axes = axes.flatten() if n_groups > 1 else [axes]

    for idx, g in enumerate(valid_groups):
        ax = axes[idx]
        group_df = go_df[go_df["GroupNum"] == g]
        cluster_name = CLUSTER_NAMES.get(g, f"Group {g}")

        # 取 Top N
        plot_df = group_df.nlargest(TOP_N_PER_GROUP, "LogP").sort_values("LogP", ascending=True)

        color = CLUSTER_COLORS.get(cluster_name, "gray")
        ax.barh(range(len(plot_df)), plot_df["Count"], color=color, edgecolor="white", height=0.6)

        ax.set_yticks(range(len(plot_df)))
        ax.set_yticklabels(plot_df["Description"], fontsize=8)
        ax.invert_yaxis()

        ax.set_xlabel("Count", fontsize=9)
        ax.set_title(f"{cluster_name}", fontsize=11, fontweight="bold")
        ax.xaxis.grid(True, linestyle="--", alpha=0.4)
        ax.set_axisbelow(True)

        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)

    # 隐藏多余的子图
    for idx in range(n_groups, len(axes)):
        axes[idx].set_visible(False)

    plt.suptitle("GO Biological Processes Enrichment by Cluster", fontsize=14, fontweight="bold", y=1.0)
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, f"GO_ByCluster_Faceted_{RUN_TIMESTAMP}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ 分面 GO 柱状图已保存: {out_path}")


if __name__ == "__main__":
    print("📊 生成 Metascape 汇总图...")
    plot_summary_go_barplot()
    plot_summary_go_by_cluster()
    print(f"\n🎉 完成！图片保存在: {os.path.abspath(OUT_DIR)}")
