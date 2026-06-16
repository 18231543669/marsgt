import numpy as np
import os

print("=== pred_label.npy ===")
pred = np.load('test/pred_label.npy')
print(f"shape: {pred.shape}, dtype: {pred.dtype}")
print(f"前10个: {pred[:10]}")

print("\n=== pred_label 各标签细胞数 ===")
unique, counts = np.unique(pred, return_counts=True)
with open('test/sub_label.txt', 'r', encoding='utf-8') as f:
    text_labels = np.array([line.strip() for line in f.readlines()])
for u, c in sorted(zip(unique, counts), key=lambda x: x[1]):
    text = text_labels[pred == u][0]
    print(f"Label {u:2d} ({text:20s}) : {c:5d}")

print("\n=== Node_Ids.npy ===")
node_ids = np.load('test/Node_Ids.npy')
print(f"shape: {node_ids.shape}, dtype: {node_ids.dtype}")
print(f"前10个: {node_ids[:10]}")

print("\n=== sample_indices.txt ===")
with open('test/sample_indices.txt', 'r') as f:
    lines = f.readlines()
print(f"行数: {len(lines)}")
print(f"前5行: {lines[:5]}")
