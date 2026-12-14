import pandas as pd
from src import index

df = pd.read_csv("data/clean.csv")
print(index.build_index(df).groupby("country").risk_index.mean().sort_values())
print("Rank stability:", index.weight_sensitivity(df))