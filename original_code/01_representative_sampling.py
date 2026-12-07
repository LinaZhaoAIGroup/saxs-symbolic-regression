import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


file_path = "cluster=4_protein_clustered_data.csv"
df = pd.read_csv(file_path)


features = df[['mw', 'dmax', 'Rg']].values
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)


centroids = {}
for label in sorted(df['cluster'].unique()):
    pts = features_scaled[df['cluster'] == label]
    centroids[label] = pts.mean(axis=0)


distances = []
for i, row in df.iterrows():
    label = int(row['cluster'])
    distances.append(np.linalg.norm(features_scaled[i] - centroids[label]))
df['dist_to_centroid'] = distances

# 设置采样参数
rep_n = 5
rand_n = 20
target_n = rep_n + rand_n

# 分簇采样
selected = []
rng = np.random.default_rng(seed=42)  

for label, group in df.groupby('cluster'):
    grp = group.copy()

    # 质心最近样本
    rep = grp.nsmallest(rep_n, 'dist_to_centroid')

    # 剩下随机抽样
    others = grp.drop(rep.index)
    rand = others.sample(n=rand_n, random_state=42)

    selected.append(pd.concat([rep, rand]))

# 合并所有簇样本
repr_df = pd.concat(selected).reset_index(drop=True)

# 检查每个簇是否约等于 target_n
print(repr_df.groupby('cluster').size())


output_path = "representative_mixed_sample.csv"
repr_df.to_csv(output_path, index=False)
print("已保存混合抽样结果至：", output_path)