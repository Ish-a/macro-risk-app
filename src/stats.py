import pandas as pd, numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan, acorr_ljungbox
from statsmodels.stats.stattools import durbin_watson, jarque_bera
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from scipy import stats

def run_ols(df):
    d = df.dropna(subset=["gdp_growth","inflation","investment","trade","unemployment"])
    model = smf.ols("gdp_growth ~ inflation + investment + trade + unemployment", d).fit(cov_type="HC3")
    X = sm.add_constant(d[["inflation","investment","trade","unemployment"]])
    diag = {
        "n_obs": int(model.nobs),
        "r2": round(model.rsquared, 3),
        "breusch_pagan_p": round(het_breuschpagan(model.resid, model.model.exog)[1], 4),
        "durbin_watson": round(durbin_watson(model.resid), 2),
        "jarque_bera_p": round(jarque_bera(model.resid)[1], 4),
        "vif": {c: round(variance_inflation_factor(X.values, i), 2)
                for i, c in enumerate(X.columns) if c != "const"},
    }
    return model, diag

def run_arima(df, country="IND", col="gdp_growth", order=(1,0,1), horizon=5):
    s = df[df.country == country].set_index("year")[col].dropna()
    adf_p = adfuller(s.values)[1]                       # stationarity test
    fit = ARIMA(s.values, order=order).fit()
    fc = fit.get_forecast(horizon)
    last = int(s.index.max())
    years = list(range(last + 1, last + 1 + horizon))
    mean = pd.Series(fc.predicted_mean, index=years)
    ci = pd.DataFrame(fc.conf_int(), index=years, columns=["lower", "upper"])
    lb_p = acorr_ljungbox(fit.resid, lags=[5])["lb_pvalue"].iloc[0]   # leftover autocorrelation
    return fit, mean, ci, {"adf_p": round(adf_p, 4), "ljung_box_p": round(lb_p, 4),
                           "aic": round(fit.aic, 1), "n": len(s)}

def hypothesis_tests(df):
    d = df.dropna(subset=["gdp_growth","inflation"])
    hi = d[d.inflation > d.inflation.median()]["gdp_growth"]
    lo = d[d.inflation <= d.inflation.median()]["gdp_growth"]
    t = stats.ttest_ind(hi, lo, equal_var=False)
    mw = stats.mannwhitneyu(hi, lo)
    sp = stats.spearmanr(d.inflation, d.gdp_growth)
    return {
        "welch_t_p": round(t.pvalue, 4),
        "mannwhitney_p": round(mw.pvalue, 4),
        "spearman_rho": round(sp.statistic, 3), "spearman_p": round(sp.pvalue, 4),
        "mean_growth_high_infl": round(hi.mean(), 2), "mean_growth_low_infl": round(lo.mean(), 2),
    }