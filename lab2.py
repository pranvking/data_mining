import pandas as pd
import numpy as np

data = {
    'Name': ['Pranav', 'Sujal','Ramu', 'Riya'],
    'Age': [20, np.nan, 22, 21],
    'City': ['Kathmandu', 'Pokhara', None, 'Bhaktapur'],
    'Marks': [78, 88, -5, 91]
}

df = pd.DataFrame(data)

print("========== Original Dataset ==========")
print(df)

# Handling missing values
df['Age'].fillna(df['Age'].mean(), inplace=True)
df['City'].fillna('Unknown', inplace=True)

# Removing invalid marks
df = df[df['Marks'] >= 0]

print("\n========== Cleaned Dataset ==========")
print(df)

# Data Integration
extra_data = {
    'Name': ['Pranav', 'Sujal', 'Ramu', 'Riya'],
    'Section': ['A', 'B', 'C',   'A']
}

extra_df = pd.DataFrame(extra_data)

merged_df = pd.merge(df, extra_df, on='Name', how='left')

print("\n========== Integrated Dataset ==========")
print(merged_df)