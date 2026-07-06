import pandas as pd
from kmodes.kmodes import KModes
data = {
    'Food': ['Dal Bhat', 'Momo', 'Pizza', 'Burger', 'Pasta'],
    'Drink': ['Tea', 'Coffee', 'Juice', 'Soda', 'Water'],
}
df = pd.DataFrame(data)
km = KModes(n_clusters=2, init='Huang', n_init=5)
clusters = km.fit_predict(df)
df['Cluster'] = clusters
print(df)