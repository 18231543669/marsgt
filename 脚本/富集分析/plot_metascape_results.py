# -*- coding: utf-8 -*-
"""
从 Metascape Excel 结果绘制 GO 富集柱状图 和 KEGG 气泡图
支持图D风格（GO分类柱状图）和图F风格（KEGG气泡图）
"""

import os
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams

# ====================== 配置 ======================
# 请修改为您的 Metascape Excel 结果文件路径
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
METASCAPE_EXCEL = os.path.join(BASE_DIR, "富集分析输入与结果", "metascape_result.tyffnh9dr (1).xlsx")
OUT_DIR = os.path.join(BASE_DIR, "富集分析图片")
os.makedirs(OUT_DIR, exist_ok=True)
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# 每个簇/列表取 Top N 通路
TOP_N_PATHWAYS = 15

# ====================== 配色方案 ======================
GO_COLORS = {
    "GO_BP": "#66C2A5",   # 淡绿色 - Biological Process
    "GO_CC": "#FC8D62",   # 淡橙色 - Cellular Component
    "GO_MF": "#8DA0CB",   # 淡蓝色 - Molecular Function
}

# ====================== 1. 绘制 GO 富集柱状图（图D风格） ======================
def plot_go_barplot(df_go, list_name="All"):
    """
    绘制 GO 富集柱状图
    Metascape 实际格式: Category='GO Biological Processes', Description, LogP, InTerm_InList='count/total'
    """
    if df_go.empty:
        print(f"⚠️ {list_name}: GO 数据为空，跳过")
        return

    # 提取 Count 从 InTerm_InList (格式如 "52/769")
    if "InTerm_InList" in df_go.columns:
        df_go["Count"] = df_go["InTerm_InList"].astype(str).apply(
            lambda x: int(x.split("/")[0]) if "/" in x else 0
        )

    # 只取 Member 行（Summary 是汇总，Member 是具体条目）
    df_go = df_go[df_go["GroupID"].str.contains("Member", na=False)].copy()
    if df_go.empty:
        return

    # 按 LogP 排序取 Top N
    df_plot = df_go.nlargest(TOP_N_PATHWAYS, "LogP").sort_values("LogP", ascending=True)

    # 创建图形
    fig, ax = plt.subplots(figsize=(10, max(6, len(df_plot) * 0.4)))

    # GO Biological Processes 用一种颜色
    color = GO_COLORS["GO_BP"]
    bars = ax.barh(range(len(df_plot)), df_plot["Count"].values, color=color, edgecolor="white", height=0.7)

    # Y轴标签
    labels = df_plot["Description"].values
    ax.set_yticks(range(len(df_plot)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.invert_yaxis()

    # X轴
    ax.set_xlabel("Count", fontsize=11)
    ax.set_title(f"GO Enrichment Analysis - {list_name}", fontsize=13, fontweight="bold")

    # 添加网格线
    ax.xaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)

    # 图例
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=GO_COLORS["GO_BP"], label="GO Biological Processes")]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True, fontsize=9)

    # 去除边框
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    safe_name = list_name.replace(" ", "_").replace("/", "-")
    out_path = os.path.join(OUT_DIR, f"GO_Barplot_{safe_name}_{RUN_TIMESTAMP}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ GO 柱状图已保存: {out_path}")


# ====================== 2. 绘制 KEGG 气泡图（图F风格） ======================
def plot_kegg_bubble(df_kegg, list_name="All"):
    """
    绘制 KEGG 通路富集气泡图
    Metascape 实际格式: Category='KEGG Pathway', Description, LogP, InTerm_InList='count/total'
    """
    if df_kegg.empty:
        print(f"⚠️ {list_name}: KEGG 数据为空，跳过")
        return

    # 只取 Member 行
    df_kegg = df_kegg[df_kegg["GroupID"].str.contains("Member", na=False)].copy()
    if df_kegg.empty:
        return

    # 提取 Count 和 GeneRatio 从 InTerm_InList
    if "InTerm_InList" in df_kegg.columns:
        def parse_interm(x):
            if "/" in str(x):
                parts = str(x).split("/")
                return int(parts[0]), int(parts[1])
            return 0, 1
        df_kegg[["Count", "Total"]] = df_kegg["InTerm_InList"].apply(
            lambda x: pd.Series(parse_interm(x))
        )
        df_kegg["GeneRatio_num"] = df_kegg["Count"] / df_kegg["Total"]
    else:
        df_kegg["Count"] = 10
        df_kegg["GeneRatio_num"] = 0.1

    # LogP 就是 -log10(PValue)
    df_kegg["negLogP"] = df_kegg["LogP"]

    # 取 Top N
    df_plot = df_kegg.nlargest(TOP_N_PATHWAYS, "negLogP").sort_values("negLogP", ascending=True)
    if df_plot.empty:
        return

    fig, ax = plt.subplots(figsize=(10, max(6, len(df_plot) * 0.45)))

    # 气泡大小映射
    size_scale = 300
    count_max = df_plot["Count"].max()
    sizes = df_plot["Count"] / count_max * size_scale + 20

    # 颜色映射：PValue 越小颜色越深 (LogP 越大)
    scatter = ax.scatter(
        df_plot["GeneRatio_num"],
        range(len(df_plot)),
        s=sizes,
        c=df_plot["negLogP"],
        cmap="RdYlBu_r",
        edgecolors="black",
        linewidth=0.3,
        alpha=0.9,
        zorder=3
    )

    # Y轴标签
    ax.set_yticks(range(len(df_plot)))
    ax.set_yticklabels(df_plot["Description"].values, fontsize=9)

    # X轴
    ax.set_xlabel("GeneRatio", fontsize=11)
    ax.set_title(f"KEGG Pathway Enrichment - {list_name}", fontsize=13, fontweight="bold")

    # 添加网格线
    ax.xaxis.grid(True, linestyle="--", alpha=0.4)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    # 颜色条
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.6, pad=0.02)
    cbar.set_label("-log10(PValue)", fontsize=10)

    # 图例：Count 大小
    from matplotlib.lines import Line2D
    legend_sizes = [50, 150, 250]
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
               markersize=np.sqrt(s)/2, label=f"Count: {int(s/size_scale*count_max)}", markeredgecolor="black")
        for s in legend_sizes
    ]
    ax.legend(handles=legend_elements, loc="lower right", frameon=True, fontsize=8, title="Count")

    # 去除边框
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)

    plt.tight_layout()
    safe_name = list_name.replace(" ", "_").replace("/", "-")
    out_path = os.path.join(OUT_DIR, f"KEGG_Bubble_{safe_name}_{RUN_TIMESTAMP}.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"✅ KEGG 气泡图已保存: {out_path}")


# ====================== 3. 读取 Metascape Excel 并批量绘图 ======================
def process_metascape_excel():
    if not os.path.exists(METASCAPE_EXCEL):
        print(f"❌ 找不到 Metascape Excel 文件: {METASCAPE_EXCEL}")
        print("请将从 Metascape 下载的 Excel 结果文件放到上述路径，然后重新运行。")
        return

    print(f"📖 读取 Metascape 结果: {METASCAPE_EXCEL}")
    xl = pd.ExcelFile(METASCAPE_EXCEL)
    sheet_names = xl.sheet_names
    print(f"   发现 Sheets: {sheet_names}")

    # 读取 Enrichment sheet
    if "Enrichment" not in sheet_names:
        print("❌ 未找到 Enrichment Sheet")
        return

    df = xl.parse("Enrichment")
    print(f"   富集结果总行数: {len(df)}")
    print(f"   类别: {df['Category'].unique().tolist()}")

    # 获取所有 GroupID（数字部分）
    df["GroupNum"] = df["GroupID"].str.extract(r'(\d+)').astype(int)
    max_group = df["GroupNum"].max()

    # 簇名映射（根据之前 generate_metascape_input.py 的分析顺序）
    cluster_names = {
        1: "B1 B",
        2: "CD16+ Mono",
        3: "HSC",
        4: "ILC",
        5: "Lymph prog",
        6: "MK/E prog",
        7: "Normoblast",
        8: "Plasma cell",
        9: "Proerythroblast",
        10: "cDC2"
    }

    for g in range(1, max_group + 1):
        group_df = df[df["GroupNum"] == g]
        cluster_name = cluster_names.get(g, f"Group_{g}")
        print(f"\n--- 处理 {cluster_name} (Group {g}) ---")

        # 绘制 GO 图
        go_df = group_df[group_df["Category"] == "GO Biological Processes"]
        if not go_df.empty:
            plot_go_barplot(go_df, list_name=cluster_name)

        # 绘制 KEGG 图
        kegg_df = group_df[group_df["Category"] == "KEGG Pathway"]
        if not kegg_df.empty:
            plot_kegg_bubble(kegg_df, list_name=cluster_name)

        # 其他类别（WikiPathways, Reactome, CORUM）可根据需要添加

    print(f"\n🎉 全部完成！图片保存在: {os.path.abspath(OUT_DIR)}")


# ====================== 主流程 ======================
if __name__ == "__main__":
    # 设置中文字体（Windows）
    rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
    rcParams["axes.unicode_minus"] = False

    process_metascape_excel()
