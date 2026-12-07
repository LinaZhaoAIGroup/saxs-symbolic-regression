# 导入所需库
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D

# 1. 加载数据
file_path = "simulated_data.csv"  #
df = pd.read_csv(file_path)

# 2. 选择用于聚类的特征列
features = df[['mw', 'dmax', 'Rg']]

# 3. 标准化
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# 4. KMeans 聚类
kmeans = KMeans(n_clusters=4, random_state=42)
df['cluster'] = kmeans.fit_predict(features_scaled)


# 5. 将 cluster 列放到第一列
cols = ['cluster'] + [col for col in df.columns if col != 'cluster']
df_reordered = df[cols]

# 6. 保存聚类后的数据
output_path = "cluster=4_protein_clustered_data.csv"
df_reordered.to_csv(output_path, index=False)
print(f"已保存聚类结果到文件：{output_path}")



# 7. 3D 可视化（使用 mw, dmax, Rg）
fig = plt.figure(figsize=(12, 10))
ax = fig.add_subplot(111, projection='3d')

scatter = ax.scatter(
    features_scaled[:, 0],  # mw
    features_scaled[:, 1],  # dmax
    features_scaled[:, 2],  # Rg
    c=df['cluster'],
    cmap='tab10',
    s=30
)

ax.set_title("3D KMeans Clustering", fontsize=16, pad=20)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

legend = ax.legend(*scatter.legend_elements(), title="Cluster", loc="upper right")
ax.add_artist(legend)

plt.tight_layout()
plt.show()

from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# 计算聚类评估指标
sil_score = silhouette_score(features_scaled, df['cluster'])
dbi_score = davies_bouldin_score(features_scaled, df['cluster'])
chi_score = calinski_harabasz_score(features_scaled, df['cluster'])

print("聚类评估指标：")
print(f"Silhouette Score: {sil_score:.4f}")
print(f"Davies–Bouldin Index: {dbi_score:.4f}")
print(f"Calinski–Harabasz Index: {chi_score:.4f}")
