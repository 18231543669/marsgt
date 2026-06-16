import numpy as np

pred = np.load('test/pred_label.npy')
with open('test/sub_label.txt', 'r', encoding='utf-8') as f:
    text_labels = np.array([line.strip() for line in f.readlines()])

print("pred_label 各标签对应文本及细胞数:")
for u in np.unique(pred):
    mask = pred == u
    text = text_labels[mask][0]
    count = mask.sum()
    print(f"Label {u:2d} -> {text:20s} : {count:5d} cells")
