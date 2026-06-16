import os
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
from sklearn.preprocessing import MinMaxScaler
from matplotlib.patches import Patch


def degree(top_n, data_root, out_dir):
    """
    根据样本类别和边关系，找出每个类别的患者样本链接的基因中度中心性最高的top_n个标志物，举例，比如第一类患者有a,b,c,d，
    则计算所有的组学节点与这几个节点连接的所有基因，对这些基因进行度中心计算的排序。对于每一癌症亚型都要选出对应的top_n个
    基因，然后绘制与另外两个方法相同的热图，绘图方法与all（）完全一致，包括把最后一个亚型放到开头的操作.
    data_root和out_dir
    :return:
    """
    import torch
    import torch.nn.functional as F
    from torch_geometric.data import HeteroData
    from numpy import corrcoef
    from itertools import combinations
    import warnings
    warnings.filterwarnings("ignore")

    # ====================== 构图参数 ======================
    PATIENT_SIM_THRESH = 0.6
    OMIC_CORR_THRESHS = [0.7, 0.7, 0.7]
    PATIENT_OMIC_TOPK_RATIO = 0.2  # 现在设为0真的一个都没有
    CROSS_OMIC_TOP_PCT = 0.05
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ====================== 固定绘图参数 ======================
    omics_ids = [1, 2, 3]
    plt.rcParams['axes.facecolor'] = 'white'
    gene_cmap = sns.blend_palette(["#3A83B0", "#f5f5f5", "#DF464A"], as_cmap=True)

    # ====================== 读取标签 ======================
    labels_tr = pd.read_csv(os.path.join(data_root, "labels_tr.csv"), header=None).values.flatten()
    labels_te = pd.read_csv(os.path.join(data_root, "labels_te.csv"), header=None).values.flatten()
    all_labels = np.concatenate([labels_tr, labels_te])

    # ====================== 加载多组学数据 ======================
    def load_dataset(data_dir):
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

    # ====================== 构建异构图 ======================
    def build_hetero_data(full_omics, num_omics):
        data = HeteroData()
        n_patients = full_omics[0].shape[0]
        patient_features = np.concatenate(full_omics, axis=1)
        data["patient"].x = torch.tensor(patient_features, dtype=torch.float32).to(device)

        for i in range(num_omics):
            omic_feat = torch.tensor(full_omics[i].T, dtype=torch.float32).to(device)
            data[f"omic{i + 1}"].x = omic_feat

        # 患者-患者边
        cos_sim = F.cosine_similarity(data["patient"].x.unsqueeze(1), data["patient"].x.unsqueeze(0), dim=-1)
        pp_edge_index = (cos_sim > PATIENT_SIM_THRESH).nonzero(as_tuple=False).t()
        data["patient", "similar", "patient"].edge_index = pp_edge_index

        # 组学内部边
        for i in range(num_omics):
            omic_type = f"omic{i + 1}"
            corr_matrix = torch.tensor(corrcoef(full_omics[i].T), dtype=torch.float32).to(device)
            edge_index = (corr_matrix > OMIC_CORR_THRESHS[i]).nonzero(as_tuple=False).t()
            data[omic_type, "correlates", omic_type].edge_index = edge_index

        # ============================
        # 患者-组学边
        # ============================
        print("\n" + "=" * 80)
        print("📊 患者-组学边构建日志（PATIENT_OMIC_TOPK_RATIO =", PATIENT_OMIC_TOPK_RATIO, "）")
        print("=" * 80)
        print(f"👥 患者总数: {n_patients}")

        total_real_edges = 0
        total_genes = 0
        for i in range(num_omics):
            omic_type = f"omic{i + 1}"
            n_genes = full_omics[i].shape[1]
            total_genes += n_genes
            topk = int(n_genes * PATIENT_OMIC_TOPK_RATIO)

            max_possible_edges = n_patients * n_genes
            real_edges = n_patients * topk
            total_real_edges += real_edges

            print(f"\n📦 {omic_type}:")
            print(f"   基因数量             = {n_genes}")
            print(f"   每组学保留TOPK       = {topk} ({PATIENT_OMIC_TOPK_RATIO * 100}%)")
            print(f"   理论最大边数         = {max_possible_edges}")
            print(f"   实际构建边数（TOPK） = {real_edges}")

            # 构建边
            feat_values = torch.tensor(full_omics[i], dtype=torch.float32).to(device)
            _, indices = torch.topk(feat_values, k=topk, dim=1)
            patients = torch.arange(n_patients, device=device).repeat_interleave(topk)
            features = indices.flatten()
            edge_index = torch.stack([patients, features], dim=0)
            data["patient", f"has_{omic_type}", omic_type].edge_index = edge_index
            data[omic_type, f"belongs_{omic_type}", "patient"].edge_index = edge_index.flip([0])

        print(f"\n📦 所有组学基因总数 = {total_genes}")
        print(f"📦 患者-组学总边数 = {total_real_edges}")
        print("=" * 80)

        # 跨组学边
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

    # ====================== 计算度中心性 ======================
    def calculate_omic_metrics(hetero_data, full_omics, feat_names, num_omics):
        all_results = []
        gene_to_info = {}  # 基因名 → 度中心性、组学来源
        global_node_idx = 0

        for omic_id in range(num_omics):
            omic_type = f"omic{omic_id + 1}"
            node_num = hetero_data[omic_type].x.shape[0]
            gene_names = feat_names[omic_id]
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

            degree_centrality = total_degree / (node_num - 1 + 1e-8)

            for i in range(node_num):
                gene_name = gene_names[i]
                info = {
                    "gene": gene_name,
                    "omics_source": f"组学{omic_id + 1}",
                    "degree": int(total_degree[i].item()),
                    "degree_centrality": round(degree_centrality[i].item(), 6)
                }
                all_results.append(info)
                gene_to_info[gene_name] = info
                global_node_idx += 1

        return pd.DataFrame(all_results), gene_to_info

    # ====================== 【核心修复】获取每个类别的候选基因 ======================
    def get_class_candidate_genes(hetero_data, class_patient_ids, feat_names, num_omics):
        """
        获取与指定类别患者有连边的所有基因
        """
        candidate_gene_names = set()
        omic_offsets = [0]
        for i in range(num_omics):
            omic_offsets.append(omic_offsets[-1] + len(feat_names[i]))

        # 遍历所有患者-组学边类型
        for i in range(num_omics):
            omic_type = f"omic{i + 1}"
            edge_type = ("patient", f"has_{omic_type}", omic_type)

            if edge_type not in hetero_data.edge_types:
                continue

            edge_index = hetero_data[edge_type].edge_index.cpu().numpy()
            patient_ids = edge_index[0]
            gene_ids_in_omic = edge_index[1]

            # 找出属于当前类别的患者对应的基因
            class_mask = np.isin(patient_ids, class_patient_ids)
            class_gene_ids = gene_ids_in_omic[class_mask]

            # 转换为全局基因名
            for gene_id in class_gene_ids:
                gene_name = feat_names[i][gene_id]
                candidate_gene_names.add(gene_name)

        return list(candidate_gene_names)

    # ====================== 执行计算 ======================
    full_omics, feat_names, num_omics = load_dataset(data_root)
    hetero_graph = build_hetero_data(full_omics, num_omics)
    degree_df, gene_to_info = calculate_omic_metrics(hetero_graph, full_omics, feat_names, num_omics)

    # ====================== 按类别筛选 TopN 度中心基因 ======================
    unique_labels = np.unique(all_labels)
    selected_genes_raw = []
    selected_info = []

    print("\n" + "=" * 80)
    print(f"📊 Degree 方法：每个类别取【与该类患者有连边】的 Top {top_n} 基因")
    print("=" * 80)

    for cls in unique_labels:
        # 获取当前类别的所有患者ID
        class_patient_ids = np.where(all_labels == cls)[0]

        # 🔥 关键：只获取与该类患者有连边的基因作为候选
        candidate_genes = get_class_candidate_genes(hetero_graph, class_patient_ids, feat_names, num_omics)

        print(f"\n---------- 类别 {int(cls)} ----------")
        print(f"   与该类患者有连边的候选基因总数：{len(candidate_genes)}")

        if len(candidate_genes) == 0:
            print(f"   ⚠️  该类别没有任何候选基因，跳过")
            continue

        if len(candidate_genes) < top_n:
            print(f"   ⚠️  候选基因数量不足 {top_n}，仅选出 {len(candidate_genes)} 个")

        # 在候选基因中按度中心性排序
        candidate_df = pd.DataFrame([gene_to_info[g] for g in candidate_genes])
        candidate_df = candidate_df.sort_values("degree_centrality", ascending=False)
        top_genes = candidate_df.head(top_n)

        selected_genes_raw.extend(top_genes["gene"].tolist())
        for _, row in top_genes.iterrows():
            print(f"   基因：{row['gene']:20} | 来源：{row['omics_source']:10} | 度中心性：{row['degree_centrality']:.6f}")
            selected_info.append({
                "class": int(cls),
                "gene": row["gene"],
                "omics": row["omics_source"],
                "degree_centrality": row["degree_centrality"]
            })

    # 去重
    selected_genes_unique = list(dict.fromkeys(selected_genes_raw))
    print("\n" + "=" * 80)
    print(f"✅ 所有类别原始选出基因：{len(selected_genes_raw)} | 去重后：{len(selected_genes_unique)}")
    print("=" * 80)

    if len(selected_genes_unique) == 0:
        print("❌ 没有任何基因被选出，程序结束")
        return

    # 保存结果
    selected_df = pd.DataFrame(selected_info)
    selected_df.to_csv(os.path.join(out_dir, "Degree_TopGenes.csv"), index=False, encoding="utf-8-sig")

    # ====================== 合并表达矩阵 ======================
    tr_list, te_list, feat_list = [], [], []
    for omic in omics_ids:
        tr = pd.read_csv(os.path.join(data_root, f"{omic}_tr.csv"), header=None)
        te = pd.read_csv(os.path.join(data_root, f"{omic}_te.csv"), header=None)
        feats = pd.read_csv(os.path.join(data_root, f"{omic}_featname.csv"), header=None).values.flatten()
        tr_list.append(tr)
        te_list.append(te)
        feat_list.append(pd.Series(feats))
    all_expr = pd.concat([pd.concat(tr_list, axis=1), pd.concat(te_list, axis=1)], axis=0)

    # ====================== 绘图（100% 和 all() 一致） ======================
    unique_labels = np.unique(all_labels)
    last_class = unique_labels[-1]
    other_classes = unique_labels[:-1]
    new_class_order = np.concatenate([[last_class], other_classes])
    sorted_idx = np.concatenate([np.where(all_labels == c)[0] for c in new_class_order])
    sorted_labels = all_labels[sorted_idx]

    label_colors = sns.color_palette("Set3", len(unique_labels))
    label_map = {lab: col for lab, col in zip(unique_labels, label_colors)}
    sample_colors = [label_map[l] for l in sorted_labels]

    subtype_names = {
        0: 'Normal-like', 1: 'Basal-like', 2: 'HER2-enriched', 3: 'Luminal A', 4: 'Luminal B'
    }
    new_order = np.concatenate([[unique_labels[-1]], unique_labels[:-1]])
    legend_elements = [
        Patch(facecolor=label_map[lab], edgecolor='white', label=subtype_names[lab])
        for lab in new_order
    ]

    # 提取表达
    expr_mat = []
    for g in selected_genes_unique:
        for oid, fn in enumerate(feat_list):
            fn_list = fn.tolist()
            if g in fn_list:
                col_idx = fn_list.index(g)
                offset = sum(len(feat_list[t]) for t in range(oid))
                expr_mat.append(all_expr.iloc[:, offset + col_idx].values)
                break

    heat_mat = np.array(expr_mat)[:, sorted_idx]
    scaler = MinMaxScaler()
    heat_mat_norm = scaler.fit_transform(heat_mat)
    heat_mat_norm = pd.DataFrame(heat_mat_norm, index=selected_genes_unique)

    # 绘图
    g = sns.clustermap(
        heat_mat_norm, cmap=gene_cmap, row_cluster=False, col_cluster=False,
        col_colors=sample_colors, linewidths=0, figsize=(10, 10),
        cbar_kws={"label": "Expression Level"}, cbar_pos=(0.02, 0.15, 0.03, 0.5)
    )

    g.fig.legend(handles=legend_elements, loc='upper center', ncol=5,
                 bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=12)
    g.ax_heatmap.set_xticklabels([])
    g.ax_heatmap.set_yticklabels(selected_genes_unique, fontsize=14)
    g.ax_col_colors.set_yticks([])
    g.ax_row_dendrogram.set_visible(False)
    g.ax_col_dendrogram.set_visible(False)

    plt.suptitle(f"Degree-based Top{top_n} Genes", y=0.8, fontsize=14)
    plt.subplots_adjust(right=0.85, top=0.88)

    if hasattr(g, 'cax'):
        g.cax.set_position([0.1, 0.05, 0.02, 0.6])
        g.cax.set_ylabel("Expression Level", rotation=90, labelpad=10, fontsize=12)

    plt.savefig(os.path.join(out_dir, "Degree_TopN_Heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n🎉 Degree 方法运行完成！热图已保存！")
    print(f"📁 输出目录：{out_dir}")
def graph(top_n,data_root,out_dir):
    # ====================== 固定参数 ======================
    omics_ids = [1, 2, 3]
    plt.rcParams['axes.facecolor'] = 'white'
    gene_cmap = sns.blend_palette(["#3A83B0", "#f5f5f5", "#DF464A"], as_cmap=True)

    # ====================== 读取标签 ======================
    labels_tr = pd.read_csv(os.path.join(data_root, "labels_tr.csv"), header=None).values.flatten()
    labels_te = pd.read_csv(os.path.join(data_root, "labels_te.csv"), header=None).values.flatten()
    all_labels = np.concatenate([labels_tr, labels_te])

    # ====================== 合并三个组学数据 ======================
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
    all_expr = pd.concat([tr_all, te_all], axis=0)

    # ==============================
    # 核心：Graph 方法 —— 按类别平均表达（连接权重）排序
    # ==============================
    unique_labels = np.unique(all_labels)
    selected_genes_raw = []
    selected_info = []

    print("=" * 80)
    print(f"📊 Graph 方法：每个类别取平均表达 Top {top_n} 基因")
    print("=" * 80)

    for target_class in unique_labels:
        # 取出当前类别的所有样本
        mask = all_labels == target_class
        expr_class = all_expr[mask]

        # 计算每个基因的【平均表达】→ 作为连接权重
        mean_expr = expr_class.mean(axis=0).values

        # 构建评分 DataFrame
        graph_df = pd.DataFrame({
            "gene": genes_all,
            "omics": omic_source,
            "mean_expr": mean_expr
        })
        # 按平均表达从高到低排序
        graph_df = graph_df.sort_values("mean_expr", ascending=False)
        top_genes = graph_df.head(top_n)

        # 保存
        selected_genes_raw.extend(top_genes["gene"].tolist())
        print(f"\n---------- 类别 {int(target_class)} Top {top_n} 基因 ----------")
        for _, row in top_genes.iterrows():
            print(f"基因：{row['gene']:20} | 来源：{row['omics']:10} | 平均表达：{row['mean_expr']:.4f}")
            selected_info.append({
                "class": int(target_class),
                "gene": row["gene"],
                "omics": row["omics"],
                "mean_expr": row["mean_expr"]
            })

    # 去重
    selected_genes_unique = list(dict.fromkeys(selected_genes_raw))
    print("\n" + "=" * 80)
    print(f"✅ 原始选出基因：{len(selected_genes_raw)} | 去重后：{len(selected_genes_unique)}")
    print("=" * 80)

    # 保存结果
    selected_df = pd.DataFrame(selected_info)
    selected_df.to_csv(os.path.join(out_dir, "Graph_TopGenes.csv"), index=False, encoding="utf-8-sig")

    # ====================== 绘图（和 all() 完全一致） ======================
    # 最后一类放最前面
    unique_labels = np.unique(all_labels)
    last_class = unique_labels[-1]
    other_classes = unique_labels[:-1]
    new_class_order = np.concatenate([[last_class], other_classes])
    sorted_idx = np.concatenate([np.where(all_labels == c)[0] for c in new_class_order])

    sorted_labels = all_labels[sorted_idx]
    label_colors = sns.color_palette("Set3", len(unique_labels))
    label_map = {lab: col for lab, col in zip(unique_labels, label_colors)}
    sample_colors = [label_map[l] for l in sorted_labels]

    # 亚型名称
    subtype_names = {
        0: 'Normal-like',
        1: 'Basal-like',
        2: 'HER2-enriched',
        3: 'Luminal A',
        4: 'Luminal B'
    }
    new_order = np.concatenate([[unique_labels[-1]], unique_labels[:-1]])
    legend_elements = [
        Patch(facecolor=label_map[lab], edgecolor='white', label=subtype_names[lab])
        for lab in new_order
    ]

    # 提取表达矩阵
    expr_mat = []
    for g in selected_genes_unique:
        for oid, fn in enumerate(feat_list):
            fn_list = fn.tolist()
            if g in fn_list:
                col_idx = fn_list.index(g)
                offset = sum(len(feat_list[t]) for t in range(oid))
                expr_mat.append(all_expr.iloc[:, offset + col_idx].values)
                break

    heat_mat = np.array(expr_mat)[:, sorted_idx]
    scaler = MinMaxScaler()
    heat_mat_norm = scaler.fit_transform(heat_mat)
    heat_mat_norm = pd.DataFrame(heat_mat_norm, index=selected_genes_unique)

    # 绘图
    g = sns.clustermap(
        heat_mat_norm,
        cmap=gene_cmap,
        row_cluster=False,
        col_cluster=False,
        col_colors=sample_colors,
        linewidths=0,
        figsize=(10, 10),
        cbar_kws={"label": "Expression Level", "orientation": "vertical"},
        cbar_pos=(0.02, 0.15, 0.03, 0.5)
    )

    # 图例
    g.fig.legend(
        handles=legend_elements,
        loc='upper center',
        ncol=5,
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        fontsize=12
    )

    g.ax_heatmap.set_xticklabels([])
    g.ax_heatmap.set_yticklabels(selected_genes_unique, fontsize=14)
    g.ax_col_colors.set_yticks([])
    g.ax_row_dendrogram.set_visible(False)
    g.ax_col_dendrogram.set_visible(False)

    plt.suptitle(f"Graph-based Top{top_n} Genes", y=0.8, fontsize=14)
    plt.subplots_adjust(right=0.85, top=0.88)

    if hasattr(g, 'cax'):
        g.cax.set_position([0.1, 0.05, 0.02, 0.6])
        g.cax.set_ylabel("Expression Level", rotation=270, labelpad=15, fontsize=12)
        g.cax.set_ylabel("Expression Level", rotation=90, labelpad=10, fontsize=12, ha='center', va='bottom')
        g.cax.yaxis.set_label_coords(0, 0.5)

    plt.savefig(os.path.join(out_dir, "Graph_TopN_Heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n🎉 Graph 方法运行完成！热图已保存！")
    print(f"📁 输出目录：{out_dir}")


def graph1(top_n, data_root, out_dir):
    """
    【真正基于异构图的Graph方法】
    根据样本类别和边关系，找出每个类别的患者样本连接数最多的top_n个标志物
    逻辑：统计每个基因与该类别所有患者的直接连接数，按连接数排序取TopN
    构图参数与degree()方法完全一致，结果具有可比性
    """
    import torch
    import torch.nn.functional as F
    from torch_geometric.data import HeteroData
    from numpy import corrcoef
    from itertools import combinations
    import warnings
    warnings.filterwarnings("ignore")

    # ====================== 构图参数（与degree()完全一致，保证可比性） ======================
    PATIENT_SIM_THRESH = 0.6
    OMIC_CORR_THRESHS = [0.7, 0.7, 0.7]
    PATIENT_OMIC_TOPK_RATIO = 0.2  # 🔥 这里和degree()保持一致
    CROSS_OMIC_TOP_PCT = 0.05
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # ====================== 固定绘图参数 ======================
    omics_ids = [1, 2, 3]
    plt.rcParams['axes.facecolor'] = 'white'
    gene_cmap = sns.blend_palette(["#3A83B0", "#f5f5f5", "#DF464A"], as_cmap=True)

    # ====================== 读取标签 ======================
    labels_tr = pd.read_csv(os.path.join(data_root, "labels_tr.csv"), header=None).values.flatten()
    labels_te = pd.read_csv(os.path.join(data_root, "labels_te.csv"), header=None).values.flatten()
    all_labels = np.concatenate([labels_tr, labels_te])

    # ====================== 加载多组学数据 ======================
    def load_dataset(data_dir):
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

    # ====================== 构建异构图（与degree()完全一致） ======================
    def build_hetero_data(full_omics, num_omics):
        data = HeteroData()
        n_patients = full_omics[0].shape[0]
        patient_features = np.concatenate(full_omics, axis=1)
        data["patient"].x = torch.tensor(patient_features, dtype=torch.float32).to(device)

        for i in range(num_omics):
            omic_feat = torch.tensor(full_omics[i].T, dtype=torch.float32).to(device)
            data[f"omic{i + 1}"].x = omic_feat

        # 患者-患者边
        cos_sim = F.cosine_similarity(data["patient"].x.unsqueeze(1), data["patient"].x.unsqueeze(0), dim=-1)
        pp_edge_index = (cos_sim > PATIENT_SIM_THRESH).nonzero(as_tuple=False).t()
        data["patient", "similar", "patient"].edge_index = pp_edge_index

        # 组学内部边
        for i in range(num_omics):
            omic_type = f"omic{i + 1}"
            corr_matrix = torch.tensor(corrcoef(full_omics[i].T), dtype=torch.float32).to(device)
            edge_index = (corr_matrix > OMIC_CORR_THRESHS[i]).nonzero(as_tuple=False).t()
            data[omic_type, "correlates", omic_type].edge_index = edge_index

        # 患者-组学边
        print("\n" + "=" * 80)
        print("📊 患者-组学边构建日志（PATIENT_OMIC_TOPK_RATIO =", PATIENT_OMIC_TOPK_RATIO, "）")
        print("=" * 80)
        print(f"👥 患者总数: {n_patients}")

        total_real_edges = 0
        total_genes = 0
        for i in range(num_omics):
            omic_type = f"omic{i + 1}"
            n_genes = full_omics[i].shape[1]
            total_genes += n_genes
            topk = int(n_genes * PATIENT_OMIC_TOPK_RATIO)

            max_possible_edges = n_patients * n_genes
            real_edges = n_patients * topk
            total_real_edges += real_edges

            print(f"\n📦 {omic_type}:")
            print(f"   基因数量             = {n_genes}")
            print(f"   每组学保留TOPK       = {topk} ({PATIENT_OMIC_TOPK_RATIO * 100}%)")
            print(f"   理论最大边数         = {max_possible_edges}")
            print(f"   实际构建边数（TOPK） = {real_edges}")

            feat_values = torch.tensor(full_omics[i], dtype=torch.float32).to(device)
            _, indices = torch.topk(feat_values, k=topk, dim=1)
            patients = torch.arange(n_patients, device=device).repeat_interleave(topk)
            features = indices.flatten()
            edge_index = torch.stack([patients, features], dim=0)
            data["patient", f"has_{omic_type}", omic_type].edge_index = edge_index
            data[omic_type, f"belongs_{omic_type}", "patient"].edge_index = edge_index.flip([0])

        print(f"\n📦 所有组学基因总数 = {total_genes}")
        print(f"📦 患者-组学总边数 = {total_real_edges}")
        print("=" * 80)

        # 跨组学边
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

    # ====================== 【Graph核心逻辑】统计每个基因与该类患者的连接数 ======================
    def get_class_gene_connection_counts(hetero_data, class_patient_ids, feat_names, num_omics):
        """
        统计每个基因与指定类别患者的直接连接数
        """
        gene_connection_counts = {}
        omic_offsets = [0]
        for i in range(num_omics):
            omic_offsets.append(omic_offsets[-1] + len(feat_names[i]))

        # 遍历所有患者-组学边类型
        for i in range(num_omics):
            omic_type = f"omic{i + 1}"
            edge_type = ("patient", f"has_{omic_type}", omic_type)

            if edge_type not in hetero_data.edge_types:
                continue

            edge_index = hetero_data[edge_type].edge_index.cpu().numpy()
            patient_ids = edge_index[0]
            gene_ids_in_omic = edge_index[1]

            # 找出属于当前类别的患者对应的基因
            class_mask = np.isin(patient_ids, class_patient_ids)
            class_gene_ids = gene_ids_in_omic[class_mask]

            # 统计每个基因的连接数
            for gene_id in class_gene_ids:
                gene_name = feat_names[i][gene_id]
                if gene_name in gene_connection_counts:
                    gene_connection_counts[gene_name] += 1
                else:
                    gene_connection_counts[gene_name] = 1

        return gene_connection_counts

    # ====================== 执行计算 ======================
    full_omics, feat_names, num_omics = load_dataset(data_root)
    hetero_graph = build_hetero_data(full_omics, num_omics)

    # 构建基因-组学来源映射
    gene_to_omics = {}
    for i, fn in enumerate(feat_names):
        for gene in fn:
            gene_to_omics[gene] = f"组学{i + 1}"

    # ====================== 按类别筛选 TopN 连接数最多的基因 ======================
    unique_labels = np.unique(all_labels)
    selected_genes_raw = []
    selected_info = []

    print("\n" + "=" * 80)
    print(f"📊 Graph 方法：每个类别取【与该类患者连接数最多】的 Top {top_n} 基因")
    print("=" * 80)

    for cls in unique_labels:
        # 获取当前类别的所有患者ID
        class_patient_ids = np.where(all_labels == cls)[0]

        # 统计每个基因与该类患者的连接数
        gene_connection_counts = get_class_gene_connection_counts(hetero_graph, class_patient_ids, feat_names,
                                                                  num_omics)

        print(f"\n---------- 类别 {int(cls)} ----------")
        print(f"   与该类患者有连边的基因总数：{len(gene_connection_counts)}")

        if len(gene_connection_counts) == 0:
            print(f"   ⚠️  该类别没有任何基因有连边，跳过")
            continue

        if len(gene_connection_counts) < top_n:
            print(f"   ⚠️  有连边的基因数量不足 {top_n}，仅选出 {len(gene_connection_counts)} 个")

        # 按连接数从高到低排序
        sorted_genes = sorted(gene_connection_counts.items(), key=lambda x: x[1], reverse=True)
        top_genes = sorted_genes[:top_n]

        selected_genes_raw.extend([g[0] for g in top_genes])
        for gene_name, connection_count in top_genes:
            omics_source = gene_to_omics[gene_name]
            print(f"   基因：{gene_name:20} | 来源：{omics_source:10} | 连接数：{connection_count}")
            selected_info.append({
                "class": int(cls),
                "gene": gene_name,
                "omics": omics_source,
                "connection_count": connection_count
            })

    # 去重
    selected_genes_unique = list(dict.fromkeys(selected_genes_raw))
    print("\n" + "=" * 80)
    print(f"✅ 所有类别原始选出基因：{len(selected_genes_raw)} | 去重后：{len(selected_genes_unique)}")
    print("=" * 80)

    if len(selected_genes_unique) == 0:
        print("❌ 没有任何基因被选出，程序结束")
        return

    # 保存结果
    selected_df = pd.DataFrame(selected_info)
    selected_df.to_csv(os.path.join(out_dir, "Graph_TopGenes.csv"), index=False, encoding="utf-8-sig")

    # ====================== 合并表达矩阵 ======================
    tr_list, te_list, feat_list = [], [], []
    for omic in omics_ids:
        tr = pd.read_csv(os.path.join(data_root, f"{omic}_tr.csv"), header=None)
        te = pd.read_csv(os.path.join(data_root, f"{omic}_te.csv"), header=None)
        feats = pd.read_csv(os.path.join(data_root, f"{omic}_featname.csv"), header=None).values.flatten()
        tr_list.append(tr)
        te_list.append(te)
        feat_list.append(pd.Series(feats))
    all_expr = pd.concat([pd.concat(tr_list, axis=1), pd.concat(te_list, axis=1)], axis=0)

    # ====================== 绘图（100% 和原来保持一致） ======================
    unique_labels = np.unique(all_labels)
    last_class = unique_labels[-1]
    other_classes = unique_labels[:-1]
    new_class_order = np.concatenate([[last_class], other_classes])
    sorted_idx = np.concatenate([np.where(all_labels == c)[0] for c in new_class_order])
    sorted_labels = all_labels[sorted_idx]

    label_colors = sns.color_palette("Set3", len(unique_labels))
    label_map = {lab: col for lab, col in zip(unique_labels, label_colors)}
    sample_colors = [label_map[l] for l in sorted_labels]

    subtype_names = {
        0: 'Normal-like', 1: 'Basal-like', 2: 'HER2-enriched', 3: 'Luminal A', 4: 'Luminal B'
    }
    new_order = np.concatenate([[unique_labels[-1]], unique_labels[:-1]])
    legend_elements = [
        Patch(facecolor=label_map[lab], edgecolor='white', label=subtype_names[lab])
        for lab in new_order
    ]

    # 提取表达
    expr_mat = []
    for g in selected_genes_unique:
        for oid, fn in enumerate(feat_list):
            fn_list = fn.tolist()
            if g in fn_list:
                col_idx = fn_list.index(g)
                offset = sum(len(feat_list[t]) for t in range(oid))
                expr_mat.append(all_expr.iloc[:, offset + col_idx].values)
                break

    heat_mat = np.array(expr_mat)[:, sorted_idx]
    scaler = MinMaxScaler()
    heat_mat_norm = scaler.fit_transform(heat_mat)
    heat_mat_norm = pd.DataFrame(heat_mat_norm, index=selected_genes_unique)

    # 绘图
    g = sns.clustermap(
        heat_mat_norm, cmap=gene_cmap, row_cluster=False, col_cluster=False,
        col_colors=sample_colors, linewidths=0, figsize=(10, 10),
        cbar_kws={"label": "Expression Level"}, cbar_pos=(0.02, 0.15, 0.03, 0.5)
    )

    g.fig.legend(handles=legend_elements, loc='upper center', ncol=5,
                 bbox_to_anchor=(0.5, 1.0), frameon=False, fontsize=12)
    g.ax_heatmap.set_xticklabels([])
    g.ax_heatmap.set_yticklabels(selected_genes_unique, fontsize=14)
    g.ax_col_colors.set_yticks([])
    g.ax_row_dendrogram.set_visible(False)
    g.ax_col_dendrogram.set_visible(False)

    plt.suptitle(f"Graph-based Top{top_n} Genes", y=0.8, fontsize=14)
    plt.subplots_adjust(right=0.85, top=0.88)

    if hasattr(g, 'cax'):
        g.cax.set_position([0.1, 0.05, 0.02, 0.6])
        g.cax.set_ylabel("Expression Level", rotation=90, labelpad=10, fontsize=12)

    plt.savefig(os.path.join(out_dir, "Graph_TopN_Heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n🎉 Graph 方法运行完成！热图已保存！")
    print(f"📁 输出目录：{out_dir}")
def all():
    # ====================== 路径配置 ======================
    data_root = r"C:\Dong\Data\BRCA"
    out_dir = os.path.join(r"E:\论文\小论文\绘图", "heatmap_results")
    os.makedirs(out_dir, exist_ok=True)

    # ====================== 全局参数 ======================
    top_n_per_class = 6    # 每个类别取6个
    omics_ids = [1, 2, 3]

    # ========== 绘图配色（保持你原版不变） ==========
    plt.rcParams['axes.facecolor'] = 'white'
    gene_cmap = sns.blend_palette(["#3A83B0", "#f5f5f5", "#DF464A"], as_cmap=True)

    # ====================== 读取标签 ======================
    labels_tr = pd.read_csv(os.path.join(data_root, "labels_tr.csv"), header=None).values.flatten()
    labels_te = pd.read_csv(os.path.join(data_root, "labels_te.csv"), header=None).values.flatten()
    all_labels = np.concatenate([labels_tr, labels_te])

    # ====================== 合并三个组学数据 ======================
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
    all_expr = pd.concat([tr_all, te_all], axis=0)

    # ==============================
    # 核心：每个类别 VS 其余类别 差异分析 + 逐条打印
    # ==============================
    unique_labels = np.unique(all_labels)
    selected_genes_raw = []   # 不做去重，原始所有类别选出的基因
    selected_info = []

    print("="*80)
    print("📊 开始逐类别筛选：每个类别 vs 其他类别，各取Top6差异基因")
    print("="*80)

    for target_class in unique_labels:
        binary_labels = (all_labels == target_class).astype(int)
        tr_binary = binary_labels[:len(labels_tr)]

        pos_idx = tr_binary == 1
        neg_idx = tr_binary == 0

        p_list = []
        fc_list = []

        for i in range(tr_all.shape[1]):
            vec1 = tr_all.iloc[pos_idx, i].values
            vec0 = tr_all.iloc[neg_idx, i].values

            if len(vec1) < 2 or len(vec0) < 2:
                p_list.append(1.0)
                fc_list.append(0.0)
                continue

            _, p = ttest_ind(vec1, vec0, equal_var=False)
            m1, m0 = np.mean(vec1), np.mean(vec0)
            fc = np.log2((m1 + 1e-8) / (m0 + 1e-8))
            p_list.append(p)
            fc_list.append(fc)

        diff_df = pd.DataFrame({
            "gene": genes_all,
            "omics": omic_source,
            "p": p_list,
            "log2fc": fc_list
        })
        diff_df["score"] = -np.log10(diff_df["p"] + 1e-10) * np.abs(diff_df["log2fc"])
        diff_df = diff_df.sort_values("score", ascending=False)

        top = diff_df.head(top_n_per_class)
        # 先保存原始未去重
        selected_genes_raw.extend(top["gene"].tolist())

        # 控制台打印当前类别6个基因详情
        print(f"\n---------- 类别 {int(target_class)} 筛选出Top6基因 ----------")
        for idx, row in top.iterrows():
            print(f"基因：{row['gene']:20} | 来源：{row['omics']:10} | 差异得分：{row['score']:.4f}")
            selected_info.append({
                "class": int(target_class),
                "gene": row["gene"],
                "omics": row["omics"],
                "log2fc": row["log2fc"],
                "p": row["p"],
                "score": row["score"]
            })

    # ====================== 打印重复情况 & 最终去重基因 ======================
    print("\n" + "="*80)
    print(f"✅ 所有类别原始选出基因总数（未去重）：{len(selected_genes_raw)}")
    # 去重
    selected_genes_unique = list(dict.fromkeys(selected_genes_raw))
    print(f"✅ 去重后最终用于绘图的基因总数：{len(selected_genes_unique)}")
    print("="*80)

    print("\n📋 最终去重后全部基因列表：")
    for idx, g in enumerate(selected_genes_unique, 1):
        print(f"{idx:2d}. {g}")

    # 保存表格
    selected_df = pd.DataFrame(selected_info)
    selected_df.to_csv(os.path.join(out_dir, "PerClass_Top6_DEGs_WithClass.csv"), index=False, encoding="utf-8-sig")

    # ====================== 绘图（完全沿用你原来的样式不变） ======================
    # sorted_idx = np.argsort(all_labels)

    unique_labels = np.unique(all_labels)
    last_class = unique_labels[-1]
    other_classes = unique_labels[:-1]
    new_class_order = np.concatenate([[last_class], other_classes])
    sorted_idx = np.concatenate([np.where(all_labels == c)[0] for c in new_class_order])

    sorted_labels = all_labels[sorted_idx]
    unique_labels = np.unique(all_labels)
    label_colors = sns.color_palette("Set3", len(unique_labels))
    label_map = {lab: col for lab, col in zip(unique_labels, label_colors)}
    sample_colors = [label_map[l] for l in sorted_labels]
    # 0-4 对应你提供的亚型名称（顺序和颜色严格匹配）
    subtype_names = {
        0: 'Normal-like',
        1: 'Basal-like',
        2: 'HER2-enriched',
        3: 'Luminal A',
        4: 'Luminal B'
    }
    # 🔥 关键：图例顺序 = 你热图的实际顺序（最后一类放最前）
    unique_labels = np.unique(all_labels)
    last_cls = unique_labels[-1]
    other_cls = unique_labels[:-1]
    new_order = np.concatenate([[last_cls], other_cls])

    # 按新顺序构建图例
    legend_elements = [
        Patch(facecolor=label_map[lab], edgecolor='white', label=subtype_names[lab])
        for lab in new_order
    ]

    # 提取表达矩阵
    expr_mat = []
    for g in selected_genes_unique:
        for oid, fn in enumerate(feat_list):
            fn_list = fn.tolist()
            if g in fn_list:
                col_idx = fn_list.index(g)
                offset = sum(len(feat_list[t]) for t in range(oid))
                expr_mat.append(all_expr.iloc[:, offset + col_idx].values)
                break

    heat_mat = np.array(expr_mat)[:, sorted_idx]
    scaler = MinMaxScaler()
    heat_mat_norm = scaler.fit_transform(heat_mat)
    heat_mat_norm = pd.DataFrame(heat_mat_norm, index=selected_genes_unique)

    # 绘图参数完全和你给的原版一致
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
    # ---------------------- 【新增】在热图上方添加图例 ----------------------
    g.fig.legend(
        handles=legend_elements,
        loc='upper center',  # 图例居中
        ncol=5,  # 5个亚型排成一行
        bbox_to_anchor=(0.5, 1.0),  # 图例位置：(水平居中, 垂直在图上方)
        frameon=False,  # 去掉图例边框，更简洁
        fontsize=12
    )

    # ---------------------- 【调整】标题位置，给图例留出空间 ----------------------
    plt.suptitle(f"Per Class Top{top_n_per_class} DEGs", y=0.98, fontsize=14)

    g.ax_heatmap.set_xticklabels([])
    g.ax_heatmap.set_yticklabels(selected_genes_unique, fontsize=14)
    g.ax_col_colors.set_yticks([])
    g.ax_row_dendrogram.set_visible(False)
    g.ax_col_dendrogram.set_visible(False)

    plt.suptitle(f"Per Class Top{top_n_per_class} DEGs", y=0.8, fontsize=14)
    plt.subplots_adjust(right=0.85, top=0.88)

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

    plt.savefig(
        os.path.join(out_dir, "PerClass_Top6_Heatmap.png"),
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()
    print("\n🎉 运行完成，结果已保存！")
    print(f"📁 输出目录：{out_dir}")

def layer():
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
    top_n_per_class = 5
    omics_ids = [1, 2, 3]

    # ========== 你指定的绘图样式（完全不变） ==========
    plt.rcParams['axes.facecolor'] = 'white'
    gene_cmap = sns.blend_palette(["#3A83B0", "#f5f5f5", "#DF464A"], as_cmap=True)

    # ====================== 读取并 合并 全部数据 ======================
    labels_tr = pd.read_csv(os.path.join(data_root, "labels_tr.csv"), header=None).values.flatten()
    labels_te = pd.read_csv(os.path.join(data_root, "labels_te.csv"), header=None).values.flatten()
    all_labels = np.concatenate([labels_tr, labels_te])

    # 合并组学数据（训练+测试 全集）
    expr_list = []
    feat_list = []
    omic_source_list = []

    for omic in omics_ids:
        tr = pd.read_csv(os.path.join(data_root, f"{omic}_tr.csv"), header=None)
        te = pd.read_csv(os.path.join(data_root, f"{omic}_te.csv"), header=None)
        feats = pd.read_csv(os.path.join(data_root, f"{omic}_featname.csv"), header=None).values.flatten()

        expr_combined = pd.concat([tr, te], axis=0).reset_index(drop=True)
        expr_list.append(expr_combined)
        feat_list.append(pd.Series(feats))
        omic_source_list.append(pd.Series([f"组学{omic}"] * len(feats)))

    all_expr = pd.concat(expr_list, axis=1)
    genes_all = pd.concat(feat_list).values
    omic_source = pd.concat(omic_source_list).values

    # ==============================================================================
    # 【你要求的核心逻辑】相邻两类比较 + 首尾环绕比较
    # 0 → 最大号 + 1
    # 最大号 → 倒数第二号
    # 中间 → 前一个 + 后一个
    # ==============================================================================
    unique_labels = np.sort(np.unique(all_labels)).astype(int)
    n_classes = len(unique_labels)
    selected_genes = []
    selected_info = []

    print("=" * 80)
    print("📊 相邻类别差异分析 | 0号↔最大号+1号 | 最大号↔倒数第二号")
    print("=" * 80)

    for cls in unique_labels:
        # 确定要比较的相邻类别
        if cls == 0:
            compare_classes = [n_classes - 1, 1]  # 0 → 最大号 + 1
        elif cls == n_classes - 1:
            compare_classes = [n_classes - 2]  # 最大 → 倒数第二
        else:
            compare_classes = [cls - 1, cls + 1]  # 中间 → 前后各一个

        # 构建 mask：当前类别 vs 相邻类别
        mask_target = all_labels == cls
        mask_compare = np.isin(all_labels, compare_classes)

        expr_target = all_expr[mask_target]
        expr_compare = all_expr[mask_compare]

        # 差异计算
        p_list = []
        fc_list = []
        for i in range(all_expr.shape[1]):
            vec_t = expr_target.iloc[:, i].values
            vec_c = expr_compare.iloc[:, i].values
            _, p = ttest_ind(vec_t, vec_c, equal_var=False)
            m_t = np.mean(vec_t)
            m_c = np.mean(vec_c)
            fc = np.log2((m_t + 1e-8) / (m_c + 1e-8))
            p_list.append(p)
            fc_list.append(fc)

        # 打分排序
        diff_df = pd.DataFrame({
            "gene": genes_all,
            "omics": omic_source,
            "p": p_list,
            "log2fc": fc_list
        })
        diff_df["score"] = -np.log10(diff_df["p"] + 1e-10) * np.abs(diff_df["log2fc"])
        diff_df = diff_df.sort_values("score", ascending=False)
        top6 = diff_df.head(6)

        # 打印
        print(f"\n🔹 类别 {cls} 比较对象: {compare_classes}")
        for _, row in top6.iterrows():
            print(f"   {row['gene']:18} | {row['omics']} | score={row['score']:.2f}")
            selected_genes.append(row["gene"])
            selected_info.append({
                "class": cls,
                "compare_with": compare_classes,
                "gene": row["gene"],
                "omics": row["omics"],
                "log2fc": row["log2fc"],
                "p": row["p"],
                "score": row["score"]
            })

    # ====================== 打印基因列表 ======================
    print("\n" + "=" * 80)
    print(f"📋 最终选出基因总数：{len(selected_genes)}")
    print("=" * 80)
    for i, g in enumerate(selected_genes, 1):
        print(f"{i:2d}. {g}")

    pd.DataFrame(selected_info).to_csv(
        os.path.join(out_dir, "Top6_Neighbor_DEGs.csv"),
        index=False, encoding="utf-8-sig"
    )

    # ====================== 【绘图 100% 完全不动！只自动修正文字】 ======================
    sorted_idx = np.argsort(all_labels)
    sample_colors = [sns.color_palette("Set3", len(unique_labels))[int(lab)] for lab in all_labels[sorted_idx]]

    expr_mat = []
    for g in selected_genes:
        for oid, f_list in enumerate(feat_list):
            if g in f_list.values:
                col_idx = list(f_list).index(g)
                offset = sum(len(feat_list[t]) for t in range(oid))
                expr_mat.append(all_expr.iloc[:, offset + col_idx].values)
                break

    expr_mat = np.array(expr_mat)[:, sorted_idx]
    scaler = MinMaxScaler()
    mat_norm = scaler.fit_transform(expr_mat)

    # ---------------------- 你原版绘图 一行都不改 ----------------------
    g = sns.clustermap(
        mat_norm,
        cmap=gene_cmap,
        row_cluster=False,
        col_cluster=False,
        col_colors=sample_colors,
        linewidths=0,
        figsize=(10, 10),
        cbar_kws={"label": "Expression Level", "orientation": "vertical"},
        cbar_pos=(0.02, 0.15, 0.03, 0.5)
    )

    g.ax_heatmap.set_xticklabels([])
    g.ax_heatmap.set_yticklabels(selected_genes, fontsize=14)
    g.ax_col_colors.set_yticks([])
    g.ax_row_dendrogram.set_visible(False)
    g.ax_col_dendrogram.set_visible(False)

    # 只修复标题文字，其余完全不动
    plt.suptitle(f"Top6 DEGs (Neighbor Classes)", y=0.8, fontsize=14)

    plt.subplots_adjust(right=0.85, top=0.88)

    if hasattr(g, 'cax'):
        g.cax.set_position([0.1, 0.05, 0.02, 0.6])
        g.cax.set_ylabel("Expression Level", rotation=270, labelpad=15, fontsize=12)
        g.cax.set_ylabel("Expression Level", rotation=90, labelpad=10, fontsize=12, ha='center', va='bottom')
        g.cax.yaxis.set_label_coords(0, 0.5)

    plt.savefig(os.path.join(out_dir, "NeighborClass_Top6_Heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()

    print("\n🎉 全部完成！绘图无任何改动，逻辑完全按你要求！")
if __name__=="__main__":
    # all()
    # layer()
    data_root = r"C:\Dong\Data\BRCA"
    out_dir = os.path.join(r"E:\论文\小论文\绘图", "heatmap_results")
    degree(top_n=20, data_root=data_root, out_dir=out_dir)
    graph1(top_n=20, data_root=data_root, out_dir=out_dir)