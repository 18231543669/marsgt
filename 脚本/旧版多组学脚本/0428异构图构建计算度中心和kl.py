import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from scipy.stats import entropy
from numpy import corrcoef
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
from itertools import combinations
from sklearn.preprocessing import MinMaxScaler

# ====================== 全局可调节构图参数（全部外置，按需修改） ======================
database = 'BRCA'
data_root = r"C:\Dong\Data\BRCA"
out_dir = os.path.join(r"E:\论文\小论文\绘图", "hetero_node_analysis")
os.makedirs(out_dir, exist_ok=True)

# 异构图核心超参【全部可调节】
PATIENT_SIM_THRESH = 0.6  # 患者-患者 相似度阈值
OMIC_CORR_THRESHS = [0.7, 0.7, 0.7]  # 各组学内部相关系数阈值
PATIENT_OMIC_TOPK_RATIO = 0.2  # 患者-组学 TopK 比例
CROSS_OMIC_TOP_PCT = 0.05  # 跨组学关联 Top 百分比

# 绘图全局配置（和你之前热图完全一致）
top_n = 20
plt.rcParams['axes.facecolor'] = 'white'
gene_cmap = sns.blend_palette(["#3A83B0", "#f5f5f5", "#DF464A"], as_cmap=True)
warnings.filterwarnings("ignore")
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ====================== 数据集加载 ======================
def load_dataset(data_dir):
    labels_tr = pd.read_csv(os.path.join(data_dir, 'labels_tr.csv'), header=None).values.flatten()
    labels_te = pd.read_csv(os.path.join(data_dir, 'labels_te.csv'), header=None).values.flatten()

    num_omics = 3
    train_data, test_data, feat_names = [], [], []
    for i in range(1, num_omics + 1):
        featname = pd.read_csv(os.path.join(data_dir, f'{i}_featname.csv'), header=None).values.flatten()
        feat_names.append(featname)
        tr_data = pd.read_csv(os.path.join(data_dir, f'{i}_tr.csv'), header=None).values
        te_data = pd.read_csv(os.path.join(data_dir, f'{i}_te.csv'), header=None).values
        train_data.append(tr_data)
        test_data.append(te_data)

    full_omics = [np.vstack([tr, te]) for tr, te in zip(train_data, test_data)]
    return full_omics, feat_names, num_omics


# ====================== 完整原版异构图构建（已修复设备报错） ======================
def build_hetero_data(full_omics, num_omics):
    data = HeteroData()
    n_patients = full_omics[0].shape[0]

    # 患者节点特征
    patient_features = np.concatenate(full_omics, axis=1)
    data["patient"].x = torch.tensor(patient_features, dtype=torch.float32).to(device)

    # 各组学特征节点
    for i in range(num_omics):
        omic_feat = torch.tensor(full_omics[i].T, dtype=torch.float32).to(device)
        data[f"omic{i + 1}"].x = omic_feat

    # 1. 患者-患者边（参数可改：PATIENT_SIM_THRESH）
    cos_sim = F.cosine_similarity(
        data["patient"].x.unsqueeze(1),
        data["patient"].x.unsqueeze(0), dim=-1
    )
    pp_edge_index = (cos_sim > PATIENT_SIM_THRESH).nonzero(as_tuple=False).t()
    data["patient", "similar", "patient"].edge_index = pp_edge_index

    # 2. 组学内部关联边（参数可改：OMIC_CORR_THRESHS）
    for i in range(num_omics):
        omic_type = f"omic{i + 1}"
        corr_matrix = torch.tensor(corrcoef(full_omics[i].T), dtype=torch.float32).to(device)
        edge_index = (corr_matrix > OMIC_CORR_THRESHS[i]).nonzero(as_tuple=False).t()
        data[omic_type, "correlates", omic_type].edge_index = edge_index

    # 3. 患者-组学二部边（已修复：统一张量设备）
    for i in range(num_omics):
        omic_type = f"omic{i + 1}"
        feat_values = torch.tensor(full_omics[i], dtype=torch.float32).to(device)
        topk = int(full_omics[i].shape[1] * PATIENT_OMIC_TOPK_RATIO)
        _, indices = torch.topk(feat_values, k=topk, dim=1)

        # ✅ 修复点：指定 device=device，统一CPU/CUDA
        patients = torch.arange(n_patients, device=device).repeat_interleave(topk)
        features = indices.flatten()
        edge_index = torch.stack([patients, features], dim=0)
        data["patient", f"has_{omic_type}", omic_type].edge_index = edge_index
        data[omic_type, f"belongs_{omic_type}", "patient"].edge_index = edge_index.flip([0])

    # 4. 跨组学关联边（参数可改：CROSS_OMIC_TOP_PCT）
    omic_pairs = combinations(range(num_omics), 2)
    for i, j in omic_pairs:
        src_omic = f"omic{i + 1}"
        dst_omic = f"omic{j + 1}"
        src_feat_mat = full_omics[i]
        dst_feat_mat = full_omics[j]

        concat_mat = np.hstack([src_feat_mat, dst_feat_mat])
        full_corr = np.corrcoef(concat_mat.T)
        cross_corr = full_corr[:src_feat_mat.shape[1], src_feat_mat.shape[1]:]
        cross_corr_abs = torch.tensor(np.abs(cross_corr), dtype=torch.float32).to(device)

        corr_flat = cross_corr_abs.flatten()
        quantile_thresh = torch.quantile(corr_flat, q=1 - CROSS_OMIC_TOP_PCT).item()
        cross_edge_index = (cross_corr_abs >= quantile_thresh).nonzero(as_tuple=False).t()

        data[src_omic, "cross_correlates", dst_omic].edge_index = cross_edge_index
        data[dst_omic, "cross_correlates", src_omic].edge_index = cross_edge_index.flip([0])

    return data


# ====================== 组学节点：度中心性 + KL散度计算（已修复参数错误） ======================
def calculate_omic_metrics(hetero_data, full_omics, feat_names, num_omics):
    all_results = []
    global_node_idx = 0

    for omic_id in range(num_omics):
        omic_type = f"omic{omic_id + 1}"
        node_num = hetero_data[omic_type].x.shape[0]
        node_feats = hetero_data[omic_type].x.cpu().numpy()
        gene_names = feat_names[omic_id]

        # 统计总度：内部边+患者边+跨组学边
        total_degree = torch.zeros(node_num)
        for etype in hetero_data.edge_types:
            s, r, d = etype
            if s == omic_type and d == omic_type:
                eid = hetero_data[etype].edge_index.cpu()
                total_degree += torch.bincount(eid[0], minlength=node_num)
            if d == omic_type and s == "patient":
                eid = hetero_data[etype].edge_index.cpu()
                total_degree += torch.bincount(eid[1], minlength=node_num)
            if s == omic_type and "cross_correlates" in r:
                eid = hetero_data[etype].edge_index.cpu()
                total_degree += torch.bincount(eid[0], minlength=node_num)

        # 度中心性归一化
        degree_centrality = total_degree / (node_num - 1 + 1e-8)

        # KL散度计算
        feat_norm = node_feats.copy()
        feat_norm[feat_norm < 1e-8] = 1e-8
        # ✅ 修复点：numpy 数组用 keepdims=True （带s）
        feat_norm = feat_norm / feat_norm.sum(axis=1, keepdims=True)
        ref_dist = feat_norm.mean(axis=0)
        kl_list = [entropy(x, ref_dist) for x in feat_norm]

        # 存入结果
        for i in range(node_num):
            all_results.append({
                "gene": gene_names[i],
                "omics_source": f"组学{omic_id + 1}",
                "global_id": global_node_idx,
                "degree": int(total_degree[i].item()),
                "degree_centrality": round(degree_centrality[i].item(), 6),
                "kl_divergence": round(kl_list[i], 6)
            })
            global_node_idx += 1

    return pd.DataFrame(all_results)


# ====================== 【全新替换】你指定的绘图函数（100%复刻布局/逻辑） ======================
def plot_custom_heatmap(top20_df, metric_name, save_name):
    # 读取标签（完全沿用你指定的代码）
    labels_tr = pd.read_csv(os.path.join(data_root, "labels_tr.csv"), header=None).values.flatten()
    labels_te = pd.read_csv(os.path.join(data_root, "labels_te.csv"), header=None).values.flatten()

    # 合并训练集+测试集（全部样本）
    all_labels = np.concatenate([labels_tr, labels_te])
    sorted_idx = np.argsort(all_labels)
    sorted_labels = all_labels[sorted_idx]

    # 自动适配标签颜色
    unique_labels = np.unique(all_labels)
    label_colors = sns.color_palette("Set3", len(unique_labels))
    label_map = {lab: col for lab, col in zip(unique_labels, label_colors)}
    sample_colors = [label_map[l] for l in sorted_labels]

    # 提取Top基因列表
    gene_list = top20_df["gene"].tolist()

    # 合并所有组学表达矩阵
    combine_feat = np.concatenate(full_omics, axis=1)
    all_gene_arr = []

    # 匹配基因并提取表达数据
    for g in gene_list:
        for oid, fn in enumerate(feat_names):
            if g in fn:
                col_idx = list(fn).index(g)
                offset = sum([len(feat_names[t]) for t in range(oid)])
                all_gene_arr.append(combine_feat[:, offset + col_idx])
                break

    # 热图数据预处理（完全和你指定的一致）
    heat_mat = np.array(all_gene_arr)
    heat_mat = heat_mat[:, sorted_idx]
    scaler = MinMaxScaler()
    heat_mat_norm = scaler.fit_transform(heat_mat)
    heat_mat_norm = pd.DataFrame(heat_mat_norm, index=gene_list)

    # ====================== 你指定的原版绘图代码（无任何修改） ======================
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
            "orientation": "vertical"
        },
        cbar_pos=(0.02, 0.15, 0.03, 0.5)
    )

    # 样式调整
    g.ax_heatmap.set_xticklabels([])
    g.ax_heatmap.set_yticklabels(gene_list, fontsize=14)
    g.ax_col_colors.set_yticks([])
    g.ax_row_dendrogram.set_visible(False)
    g.ax_col_dendrogram.set_visible(False)

    # 调整标题位置
    plt.suptitle(f"Top20 {metric_name} | Multi-Omics Genes", y=0.8, fontsize=14)

    # 手动调整子图间距
    plt.subplots_adjust(
        right=0.85,
        top=0.88
    )

    # 色条位置调整
    if hasattr(g, 'cax'):
        g.cax.set_position([0.1, 0.05, 0.02, 0.6])
        g.cax.set_ylabel("Expression Level", rotation=270, labelpad=15, fontsize=12)
        g.cax.set_ylabel("Expression Level",
                         rotation=90,
                         labelpad=10,
                         fontsize=12,
                         ha='center',
                         va='bottom')
        g.cax.yaxis.set_label_coords(0, 0.5)

    # 保存图片
    plt.savefig(
        os.path.join(out_dir, f"{save_name}.png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# ====================== 主执行（完全不变） ======================
if __name__ == "__main__":
    # 1. 加载多组学数据
    full_omics, feat_names, num_omics = load_dataset(data_root)

    # 2. 构建完整异构图
    hetero_graph = build_hetero_data(full_omics, num_omics)
    print("✅ 异构图构建完成，所有构图参数可手动调节")

    # 3. 计算度中心性、KL散度
    metric_df = calculate_omic_metrics(hetero_graph, full_omics, feat_names, num_omics)

    # 4. 保存全量指标CSV
    metric_df.to_csv(os.path.join(out_dir, "All_Omic_Gene_Metrics.csv"), index=False, encoding="utf-8-sig")

    # 5. 提取Top20
    top20_degree = metric_df.sort_values("degree_centrality", ascending=False).head(top_n)
    top20_kl = metric_df.sort_values("kl_divergence", ascending=False).head(top_n)

    top20_degree.to_csv(os.path.join(out_dir, "Top20_DegreeCentrality.csv"), index=False, encoding="utf-8-sig")
    top20_kl.to_csv(os.path.join(out_dir, "Top20_KLDivergence.csv"), index=False, encoding="utf-8-sig")

    # 6. 控制台打印
    print("\n========== Top20 度中心性基因 ==========")
    for _, row in top20_degree.iterrows():
        print(f"{row['gene']} | {row['omics_source']} | 度中心性：{row['degree_centrality']}")

    print("\n========== Top20 KL散度基因 ==========")
    for _, row in top20_kl.iterrows():
        print(f"{row['gene']} | {row['omics_source']} | KL散度：{row['kl_divergence']}")

    # 7. 绘制两张热图（使用你指定的新版样式）
    plot_custom_heatmap(top20_degree, "Degree Centrality", "Heatmap_Top20_Degree")
    plot_custom_heatmap(top20_kl, "KL Divergence", "Heatmap_Top20_KL")

    print(f"\n🎉 全部完成！结果保存在：{out_dir}")