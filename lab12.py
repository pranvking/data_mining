import pandas as pd
from kmodes.kmodes import KModes

data = {
    'Food': ['Pizza', 'Burger', 'Pizza', 'Momo', 'Momo'],
    'Drink': ['Coke', 'Pepsi', 'Coke', 'Fanta', 'Fanta']
}

df = pd.DataFrame(data)

km = KModes(n_clusters=2, init='Huang', n_init=5)

clusters = km.fit_predict(df)

df['Cluster'] = clusters

print(df)