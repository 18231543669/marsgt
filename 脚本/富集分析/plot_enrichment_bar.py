import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import os
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
INPUT_DIR = os.path.join(PROJECT_DIR, "富集分析输入与结果")
FIG_DIR = os.path.join(PROJECT_DIR, "富集分析图片")
os.makedirs(FIG_DIR, exist_ok=True)
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

# 读取 Metascape 富集结果，取 Summary 行
enr = pd.read_excel(os.path.join(INPUT_DIR, 'metascape_result.tyffnh9dr (1).xlsx'), sheet_name='Enrichment')
summary = enr[enr['GroupID'].str.contains('Summary')].copy()
summary['negLogP'] = -summary['LogP']

cat_map = {
    'GO Biological Processes': 'GO_BP',
    'GO Cellular Components': 'GO_CC',
    'GO Molecular Functions': 'GO_MF',
}
summary['CatShort'] = summary['Category'].map(cat_map)

# 按类别分组，同类别内按 negLogP 降序
cat_order = {'GO_BP': 0, 'GO_CC': 1, 'GO_MF': 2}
summary['cat_rank'] = summary['CatShort'].map(cat_order)
summary = summary.sort_values(['cat_rank', 'negLogP'], ascending=[True, False]).reset_index(drop=True)

# 颜色 — 和示例图一致的 GO 标准色
colors = {'GO_BP': '#65C2A6', 'GO_CC': '#8EA1CB', 'GO_MF': '#FD8E63'}

# ========== 竖着的分组柱状图 ==========
fig, ax = plt.subplots(figsize=(12, 5.5))

x = range(len(summary))
bars = ax.bar(
    x, summary['negLogP'],
    color=[colors[c] for c in summary['CatShort']],
    edgecolor='white',
    linewidth=0.4,
    width=0.7,
    zorder=3,
)

# 在柱顶标注数值
for i, val in enumerate(summary['negLogP']):
    ax.text(i, val + 0.3, f'{val:.1f}', ha='center', fontsize=7.5, color='#444444')

# X 轴：通路名称，旋转 45°
ax.set_xticks(x)
ax.set_xticklabels(summary['Description'], rotation=45, ha='right', fontsize=8)

# Y 轴
ax.set_ylabel('-log10(P)', fontsize=11)
ax.set_ylim(0, summary['negLogP'].max() * 1.15)
ax.tick_params(axis='y', labelsize=9)

# 网格
ax.grid(True, axis='y', linestyle='--', alpha=0.25, zorder=0)
ax.set_axisbelow(True)

# 图例
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor=colors['GO_BP'], label='GO Biological Processes'),
    Patch(facecolor=colors['GO_CC'], label='GO Cellular Components'),
    Patch(facecolor=colors['GO_MF'], label='GO Molecular Functions'),
]
ax.legend(handles=legend_elements, loc='upper right', fontsize=8,
          framealpha=0.9, edgecolor='#cccccc')

ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
png_path = os.path.join(FIG_DIR, f'enrichment_bar_{RUN_TIMESTAMP}.png')
pdf_path = os.path.join(FIG_DIR, f'enrichment_bar_{RUN_TIMESTAMP}.pdf')
plt.savefig(png_path, dpi=200, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.savefig(pdf_path, bbox_inches='tight',
            facecolor='white', edgecolor='none')
plt.close()
print(f'Done: {png_path}, {pdf_path}')
