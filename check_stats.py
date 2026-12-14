import pandas as pd
from src import stats

df = pd.read_csv("data/clean.csv")
model, diag = stats.run_ols(df)
print(model.summary())
print(diag)
fit, mean, ci, adiag = stats.run_arima(df)
print(mean)
print(adiag)
print(stats.hypothesis_tests(df))