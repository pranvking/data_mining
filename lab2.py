import pandas as pd
import numpy as np

# Creating dataset
data = {
    'Name': ['Palpasa', 'Ram', 'Hari', 'Geeta'],
    'Age': [10, np.nan, 20, 18],
    'City': ['Kathmandu', 'Pokhara', None, 'Bhaktapur'],
    'Marks': [60, 70, -10, 80]
}

df = pd.DataFrame(data)

print("========== Original Dataset ==========")
print(df)

# Filling missing Age with mean value
df['Age'] = df['Age'].fillna(df['Age'].mean())

# Filling missing City with 'Unknown'
df['City'] = df['City'].fillna('Unknown')

# Removing rows with negative marks
df = df[df['Marks'] >= 0]

print("\n========== Cleaned Dataset ==========")
print(df)

# Additional dataset
extra_data = {
    'Name': ['Palpasa', 'Ram', 'Hari', 'Geeta'],
    'Section': ['A', 'B', 'C', 'A']
}

extra_df = pd.DataFrame(extra_data)

# Merging datasets
merged_df = pd.merge(df, extra_df, on='Name', how='left')

print("\n========== Integrated Dataset ==========")
print(merged_df)