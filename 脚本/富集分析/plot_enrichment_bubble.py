import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
import numpy as np
import os
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
INPUT_DIR = os.path.join(PROJECT_DIR, "富集分析输入与结果")
FIG_DIR = os.path.join(PROJECT_DIR, "富集分析图片")
os.makedirs(FIG_DIR, exist_ok=True)
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

# 字体设置
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

# 读取数据
df = pd.read_csv(os.path.join(INPUT_DIR, 'enrichment_input.csv'))

# 计算 -log10(pvalue) 用于颜色梯度
df['neg_log10_p'] = -np.log10(df['pvalue'])

# 按 RichFactor 升序排列
df = df.sort_values('RichFactor', ascending=True).reset_index(drop=True)

# 画图
fig, ax = plt.subplots(figsize=(9, 5.5))

# 气泡大小：缩小缩放因子，避免超出边界
# 面积与 Count 成正比，max=20 对应 size=200
size = df['Count'] * 10

# 颜色映射：橙色(高p值/低显著性) → 紫色(低p值/高显著性)
cmap = LinearSegmentedColormap.from_list(
    'pvalue_grad',
    ['#F5A623', '#E87D3E', '#D94F4F', '#9B3B6B', '#6B2D5C'],
    N=256,
)
norm = plt.Normalize(vmin=df['neg_log10_p'].min(), vmax=df['neg_log10_p'].max())

scatter = ax.scatter(
    df['RichFactor'],
    range(len(df)),
    s=size,
    c=df['neg_log10_p'],
    cmap=cmap,
    norm=norm,
    alpha=0.85,
    edgecolors='#444444',
    linewidth=0.4,
    zorder=3,
)

# Y 轴标签
ax.set_yticks(range(len(df)))
ax.set_yticklabels(df['Description'], fontsize=8)

# X 轴
ax.set_xlabel('RichFactor', fontsize=11)
ax.set_xlim(0, 0.36)
ax.tick_params(axis='x', labelsize=9)

# 网格
ax.grid(True, axis='both', linestyle='--', alpha=0.25, zorder=0)
ax.set_axisbelow(True)

# 图例 - 气泡大小（缩小版）
count_vals = [4, 9, 13, 20]
legend_size_spots = []
for cnt in count_vals:
    legend_size_spots.append(
        ax.scatter([], [], s=cnt * 10, c='gray', alpha=0.5,
                   edgecolors='#444444', linewidth=0.4)
    )
leg1 = ax.legend(
    legend_size_spots, ['4', '9', '13', '20'],
    title='Count', loc='lower right', fontsize=7,
    title_fontsize=8, framealpha=0.85, ncol=4,
    handletextpad=0.5, columnspacing=0.8,
)
leg1.get_title().set_fontweight('bold')
ax.add_artist(leg1)

# Colorbar（PValue 颜色条）
cbar = plt.colorbar(
    ScalarMappable(norm=norm, cmap=cmap),
    ax=ax, shrink=0.4, aspect=20, pad=0.03,
)
cbar.set_label('PValue', fontsize=9, fontweight='bold')
# 把 colorbar 的刻度标成原始 pvalue 格式
p_ticks = [1e-12, 1e-10, 1e-8, 1e-6]
cbar.set_ticks([-np.log10(p) for p in p_ticks])
cbar.set_ticklabels(['1e-12', '1e-10', '1e-8', '1e-6'])
cbar.ax.tick_params(labelsize=7)

# 去掉上下右边框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
png_path = os.path.join(FIG_DIR, f'enrichment_bubble_{RUN_TIMESTAMP}.png')
pdf_path = os.path.join(FIG_DIR, f'enrichment_bubble_{RUN_TIMESTAMP}.pdf')
plt.savefig(png_path, dpi=200, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.savefig(pdf_path, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print(f'Done: {png_path}, {pdf_path}')
