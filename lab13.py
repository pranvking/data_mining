import numpy as np
from scipy.spatial.distance import cdist
X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [3, 8],
    [2, 9],
    [8, 10]
])
k = 2
medoid_indices = [0, 3]
medoids = X[medoid_indices]
for iteration in range(5):
    distances = cdist(X, medoids, metric='euclidean')
    labels = np.argmin(distances, axis=1)
    new_medoids = []
    for cluster_id in range(k):
        cluster_points = X[labels == cluster_id]
        cluster_distances = cdist(
            cluster_points,
            cluster_points,
            metric='euclidean'
        )
        total_distances = cluster_distances.sum(axis=1)
        medoid = cluster_points[np.argmin(total_distances)]
        new_medoids.append(medoid)
    medoids = np.array(new_medoids)
print("Final Medoids:")
print(medoids)
print("\nCluster Labels:")
print(labels)
