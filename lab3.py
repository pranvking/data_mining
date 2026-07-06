import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
dataset = [
    ['Soap', 'Shampoo'],
    ['Toothpaste','Soap','Toothbrush'],
    ['Milk', 'Diaper', 'Fanta', 'Coke'],
]
te = TransactionEncoder()
te_data = te.fit(dataset).transform(dataset)
df = pd.DataFrame(te_data, columns=te.columns_)
print("========== Transaction Dataset ==========")
print(df)
frequent_itemsets = apriori(
    df,
    min_support=0.4,
    use_colnames=True
)
print("\n========== Frequent Itemsets ==========")
print(frequent_itemsets)
rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=0.6
)
print("\n========== Association Rules ==========")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])