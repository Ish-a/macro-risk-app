import numpy as np, pandas as pd, optuna
from scipy.stats import spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

optuna.logging.set_verbosity(optuna.logging.WARNING)
FEATURES = ["inflation","unemployment","current_account","investment","trade","private_credit","fx_change"]

def prepare(df):
    d = df.copy()
    d["growth_change"] = d.groupby("country")["gdp_growth"].diff()
    d["stress"] = ((d.gdp_growth < 0) | (d.growth_change <= -4)).astype(int)
    d = d.dropna(subset=["gdp_growth"])
    # drop features with >40% missing, median-impute the rest
    feats = [f for f in FEATURES if d[f].isna().mean() < 0.40]
    d[feats] = d[feats].fillna(d[feats].median())
    X = StandardScaler().fit_transform(d[feats])
    return d.reset_index(drop=True), X, d["stress"].values, feats

def _score(X, params, seed):
    m = IsolationForest(**params, random_state=seed).fit(X)
    return -m.score_samples(X)          # higher = more anomalous

def tune(X, y, seed=0, n_trials=25):
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400),
            "max_samples":  trial.suggest_float("max_samples", 0.3, 1.0),
            "max_features": trial.suggest_float("max_features", 0.4, 1.0),
        }
        return roc_auc_score(y, _score(X, params, seed))
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, study.best_value

def stability_check(X, y, seeds=(0,1,2,3,4), n_trials=25):
    rows, score_vectors = [], []
    for s in seeds:
        params, auc = tune(X, y, seed=s, n_trials=n_trials)
        score_vectors.append(_score(X, params, s))
        rows.append({"seed": s, "best_auc": round(auc,3), **{k: round(v,3) for k,v in params.items()}})
    res = pd.DataFrame(rows)
    corrs = [spearmanr(score_vectors[i], score_vectors[j]).statistic
             for i in range(len(seeds)) for j in range(i+1, len(seeds))]
    summary = {"auc_mean": round(res.best_auc.mean(),3), "auc_std": round(res.best_auc.std(),3),
               "mean_rank_corr_between_seeds": round(float(np.mean(corrs)),3)}
    return res, summary

def final_model(X, d, params, seed=42, contamination=0.08):
    m = IsolationForest(**params, contamination=contamination, random_state=seed).fit(X)
    d = d.copy()
    d["anomaly_score"] = -m.score_samples(X)
    d["is_anomaly"] = (m.predict(X) == -1).astype(int)
    return d