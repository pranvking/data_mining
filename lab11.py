import numpy as np
from sklearn.cluster import KMeans

X = np.array([
    [1,2],
    [1,4],
    [1,0],
    [10,2],
    [10,4],
    [10,0]
])

kmeans = KMeans(n_clusters=2, random_state=42)

kmeans.fit(X)

print("Cluster Centers:")
print(kmeans.cluster_centers_)

print("\nLabels:")
print(kmeans.labels_)