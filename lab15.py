import numpy as np
from sklearn.cluster import KMeans
def divisive_clustering(data, clusters_required):
    clusters = [data]
    while len(clusters) < clusters_required:
        clusters.sort(key=lambda x: len(x), reverse=True)
        largest = clusters.pop(0)
        km = KMeans(n_clusters=2, random_state=42)
        km.fit(largest)
        c1 = largest[km.labels_ == 0]
        c2 = largest[km.labels_ == 1]
        clusters.append(c1)
        clusters.append(c2)
    return clusters
X = np.array([
    [1,2],
    [2,3],
    [2,4],
    [6,8],
    [7,10],
    [2,11]
])
result = divisive_clustering(X, 3)
for i, cluster in enumerate(result):
    print(f"\nCluster {i+1}")
    print(cluster)
