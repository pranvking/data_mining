import numpy as np
from sklearn.cluster import DBSCAN

X = np.array([
    [1,2],
    [2,2],
    [2,3],
    [8,7],
    [8,8],
    [25,80]
])

dbscan = DBSCAN(eps=3, min_samples=2)

labels = dbscan.fit_predict(X)

print("DBSCAN Labels:")
print(labels)
