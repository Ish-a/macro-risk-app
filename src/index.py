import pandas as pd, numpy as np

# +1 = higher value means higher risk, -1 = lower value means higher risk
COMPONENTS = {"inflation": +1, "unemployment": +1, "gdp_growth": -1,
              "current_account": -1, "fx_change": +1}
WEIGHTS = {"inflation": .25, "unemployment": .20, "gdp_growth": .25,
           "current_account": .15, "fx_change": .15}

def build_index(df, weights=WEIGHTS):
    d = df.copy()
    cols = list(COMPONENTS)
    d[cols] = d[cols].fillna(d[cols].median())
    z = (d[cols] - d[cols].mean()) / d[cols].std()
    for c, sign in COMPONENTS.items():
        z[c] = z[c].clip(-3, 3) * sign          # cap extremes so outliers don't dominate
    raw = sum(z[c] * w for c, w in weights.items())
    d["risk_index"] = ((raw - raw.min()) / (raw.max() - raw.min()) * 100).round(1)
    return d

def weight_sensitivity(df, n=200, seed=0):
    """Do country rankings survive random weight changes? (1.0 = perfectly)"""
    rng = np.random.default_rng(seed)
    base = build_index(df).groupby("country").risk_index.mean().rank()
    corrs = []
    for _ in range(n):
        w = rng.dirichlet(np.ones(len(WEIGHTS)))
        alt = build_index(df, dict(zip(WEIGHTS, w))).groupby("country").risk_index.mean().rank()
        corrs.append(base.corr(alt, method="spearman"))
    return round(float(np.mean(corrs)), 3)