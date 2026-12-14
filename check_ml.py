import pandas as pd
from src import ml

df = pd.read_csv("data/clean.csv")
d, X, y, feats = ml.prepare(df)
print("Features used:", feats, "| stress years:", y.sum(), "of", len(y))
res, summary = ml.stability_check(X, y, n_trials=10)   # 10 for a quick test
print(res)
print(summary)