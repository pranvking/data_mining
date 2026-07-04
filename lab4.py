import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

dataset = [
    ['Rice', 'Milk', 'Eggs'],
    ['Rice', 'Butter'],
    ['Milk', 'Eggs'],
    ['Rice', 'Milk', 'Butter'],
    ['Milk', 'Butter']
]

te = TransactionEncoder()
data = te.fit(dataset).transform(dataset)

df = pd.DataFrame(data, columns=te.columns_)

frequent_itemsets = fpgrowth(df, min_support=0.4, use_colnames=True)

print("Frequent Itemsets:")
print(frequent_itemsets)

rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.6)

print("\nAssociation Rules:")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

