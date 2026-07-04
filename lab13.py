import numpy as np
from scipy.spatial.distance import cdist

# Dataset
X = np.array([
    [1, 2],
    [2, 3],
    [3, 4],
    [8, 8],
    [9, 9],
    [10, 10]
])

# Number of clusters
k = 2

# Randomly choose initial medoids
medoid_indices = [0, 3]
medoids = X[medoid_indices]

for iteration in range(5):

    # Calculate distances from points to medoids
    distances = cdist(X, medoids, metric='euclidean')

    # Assign clusters
    labels = np.argmin(distances, axis=1)

    # Update medoids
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
