import numpy as np
from sklearn.cluster import DBSCAN
X = np.array([
    [2,2],
    [2,2],
    [3,3],
    [4,7],
    [3,8],
    [20,80]
])
dbscan = DBSCAN(eps=3, min_samples=2)
labels = dbscan.fit_predict(X)
print("DBSCAN Labels:")
print(labels)
