import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
from sklearn.preprocessing import MinMaxScaler

# ====================== 路径配置 ======================
data_root = r"C:\Dong\Data\BRCA"
out_dir = os.path.join(r"E:\论文\小论文\绘图", "heatmap_results")
os.makedirs(out_dir, exist_ok=True)

# ====================== 全局参数 ======================
top_n = 20
omics_ids = [1, 2, 3]

# ========== 核心：低饱和度 淡蓝-淡红 柔和色板 ==========
plt.rcParams['axes.facecolor'] = 'white'
# 自定义：#3A83B0（小值） → #DF464A（大值），平淡柔和色
gene_cmap = sns.blend_palette(["#3A83B0", "#f5f5f5", "#DF464A"], as_cmap=True)

# ====================== 读取标签 ======================
labels_tr = pd.read_csv(os.path.join(data_root, "labels_tr.csv"), header=None).values.flatten()
labels_te = pd.read_csv(os.path.join(data_root, "labels_te.csv"), header=None).values.flatten()

# ====================== 合并训练集+测试集（全部样本） ======================
all_labels = np.concatenate([labels_tr, labels_te])
sorted_idx = np.argsort(all_labels)
sorted_labels = all_labels[sorted_idx]

# 自动适配标签颜色（无KeyError）
unique_labels = np.unique(all_labels)
label_colors = sns.color_palette("Set3", len(unique_labels))
label_map = {lab: col for lab, col in zip(unique_labels, label_colors)}
sample_colors = [label_map[l] for l in sorted_labels]

# ====================== 合并三个组学数据 + 标注基因所属组学 ======================
tr_list, te_list, feat_list, omic_source_list = [], [], [], []
for omic in omics_ids:
    tr = pd.read_csv(os.path.join(data_root, f"{omic}_tr.csv"), header=None)
    te = pd.read_csv(os.path.join(data_root, f"{omic}_te.csv"), header=None)
    feats = pd.read_csv(os.path.join(data_root, f"{omic}_featname.csv"), header=None).values.flatten()

    tr_list.append(tr)
    te_list.append(te)
    feat_list.append(pd.Series(feats))
    omic_source_list.append(pd.Series([f"组学{omic}"] * len(feats)))

tr_all = pd.concat(tr_list, axis=1)
te_all = pd.concat(te_list, axis=1)
genes_all = pd.concat(feat_list).values
omic_source = pd.concat(omic_source_list).values

# 合并所有样本表达矩阵
all_expr = pd.concat([tr_all, te_all], axis=0)

# ====================== 全局统一差异分析 ======================
pos_idx = labels_tr == 0
neg_idx = labels_tr == 1
p_list, fc_list = [], []

for i in range(tr_all.shape[1]):
    vec0 = tr_all.iloc[pos_idx, i].values
    vec1 = tr_all.iloc[neg_idx, i].values
    _, p = ttest_ind(vec0, vec1, equal_var=False)
    mean0, mean1 = np.mean(vec0), np.mean(vec1)
    fc = np.log2((mean1 + 1e-8) / (mean0 + 1e-8))
    p_list.append(p)
    fc_list.append(fc)

# 综合差异打分，筛选全局Top20
diff_df = pd.DataFrame({
    "gene": genes_all,
    "omics_source": omic_source,
    "p_value": p_list,
    "log2FC": fc_list
})
diff_df["diff_score"] = -np.log10(diff_df["p_value"] + 1e-10) * np.abs(diff_df["log2FC"])
diff_df = diff_df.sort_values("diff_score", ascending=False)
top20_gene = diff_df.head(top_n)["gene"].tolist()
top20_idx = diff_df.head(top_n).index.tolist()

# ====================== 控制台打印 ======================
print("\n" + "=" * 60)
print(f"📊 筛选出的Top{top_n}差异标志物及所属组学：")
print("=" * 60)
top20_df = diff_df.head(top_n)[["gene", "omics_source"]].reset_index(drop=True)
for idx, row in top20_df.iterrows():
    print(f"第{idx + 1}个: {row['gene']} | 来源：{row['omics_source']}")
print("=" * 60 + "\n")

# 保存差异基因表
diff_df.to_csv(os.path.join(out_dir, "Combined_Omics_DEGs.csv"), index=False)

# ====================== 表达矩阵处理 + 归一化 ======================
heat_mat = all_expr.iloc[:, top20_idx].T
heat_mat = heat_mat.iloc[:, sorted_idx]

scaler = MinMaxScaler()
heat_mat_norm = scaler.fit_transform(heat_mat)
heat_mat_norm = pd.DataFrame(heat_mat_norm, index=top20_gene)

# ====================== 绘图 ======================
# 方案1：使用标准clustermap，之后手动调整色条位置
g = sns.clustermap(
    heat_mat_norm,
    cmap=gene_cmap,
    row_cluster=False,
    col_cluster=False,
    col_colors=sample_colors,
    linewidths=0,
    figsize=(10, 10),
    cbar_kws={
        "label": "Expression Level",
        "orientation": "vertical"  # 明确指定方向
    },
    # 🔥 修正：使用合适的cbar_pos值
    cbar_pos=(0.02, 0.15, 0.03, 0.5)  # (left, bottom, width, height)
    # 或者完全去掉cbar_pos参数，在绘图后手动调整
)
# 样式调整
g.ax_heatmap.set_xticklabels([])
g.ax_heatmap.set_yticklabels(top20_gene, fontsize=14)
g.ax_col_colors.set_yticks([])
g.ax_row_dendrogram.set_visible(False)
g.ax_col_dendrogram.set_visible(False)

# 调整标题位置
plt.suptitle("Combined Three Omics | Top 20 Differentially Expressed Genes", y=0.8, fontsize=14)

# 手动调整子图间距
plt.subplots_adjust(
    right=0.85,  # 为色条留出空间
    top=0.88     # 为标题留出空间
)

# 如果需要进一步调整色条的位置
if hasattr(g, 'cax'):
    # 直接设置色条的位置
    g.cax.set_position([0.1, 0.05, 0.02, 0.6])
    g.cax.set_ylabel("Expression Level", rotation=270, labelpad=15, fontsize=12)
    # 在色条左边添加标签
    g.cax.set_ylabel("Expression Level",
                     rotation=90,  # 旋转90度，使文字垂直
                     labelpad=10,  # 调整标签与色条的距离
                     fontsize=12,
                     ha='center',  # 水平居中
                     va='bottom')  # 垂直底部对齐

    # 可选：调整标签位置
    g.cax.yaxis.set_label_coords(0, 0.5)  # 将标签向左移动
plt.savefig(
    os.path.join(out_dir, "Combined_AllSamples_Heatmap.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.close()

print("✅ 运行完成")
print("✅ 已合并训练+测试集全部样本")
print("✅ 图例已调整 | 标题已调整")
print("✅ CSV文件已标注组学来源 | 控制台打印完成")