import streamlit as st, pandas as pd, duckdb
from src import data, db, stats, ml, index, llm, safety

st.set_page_config(page_title="Macro Risk Analytics", layout="wide")
st.title("AI-Assisted Macro Risk Analytics")

@st.cache_data
def load():
    return pd.read_csv("data/clean.csv")

@st.cache_data
def run_pipeline(df):
    d, X, y, feats = ml.prepare(df)
    res, summary = ml.stability_check(X, y, n_trials=25)
    best = res.sort_values("best_auc", ascending=False).iloc[0]
    params = {k: best[k] for k in ["n_estimators", "max_samples", "max_features"]}
    params["n_estimators"] = int(params["n_estimators"])
    scored = ml.final_model(X, d, params)
    scored = index.build_index(scored)
    return scored, res, summary, feats

@st.cache_data
def cached_sensitivity(df):
    return index.weight_sensitivity(df)

@st.cache_resource
def setup_db(_scored):
    """Build the database once, then hand back a READ-ONLY connection."""
    db.build_db()
    con = duckdb.connect(db.DB_PATH)
    con.register("scored_df", _scored[["country", "year", "risk_index", "anomaly_score", "is_anomaly"]])
    con.execute("CREATE OR REPLACE TABLE scored AS SELECT * FROM scored_df")
    con.close()
    return db.get_readonly_con()

df = load()
with st.spinner("First run: tuning the model (1-2 minutes)..."):
    scored, stab_df, stab_summary, feats = run_pipeline(df)
ro = setup_db(scored)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Data quality", "Statistics", "Anomalies & stability", "Risk index", "Ask & explain"])

with tab1:
    p = data.profile(df)
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", p["n_rows"]); c2.metric("Duplicates", p["n_duplicates"])
    c3.metric("Sample size OK", "Yes" if p["sample_ok_total"] else "No")
    st.subheader("Missing values (%)"); st.bar_chart(pd.Series(p["missing_pct"]))
    st.subheader("Rows per country"); st.bar_chart(pd.Series(p["rows_per_country"]))
    if p["countries_too_small"]:
        st.warning(f"Small samples: {p['countries_too_small']}")

with tab2:
    model, diag = stats.run_ols(df)
    st.subheader("OLS: GDP growth (robust SE)")
    st.text(model.summary().as_text()); st.json(diag)
    countries = sorted(df.country.unique())
    country = st.selectbox("Forecast country", countries, index=countries.index("IND"))
    fit, mean, ci, adiag = stats.run_arima(df, country=country)
    st.json(adiag)
    actual = df[df.country == country].set_index("year")["gdp_growth"].rename("actual")
    st.line_chart(pd.concat([actual, mean.rename("forecast")], axis=1))
    st.subheader("Hypothesis tests")
    tests = stats.hypothesis_tests(df); st.json(tests)

with tab3:
    st.dataframe(stab_df); st.json(stab_summary)
    st.subheader("Flagged anomalies")
    st.dataframe(scored[scored.is_anomaly == 1][["country", "year", "anomaly_score", "stress"]]
                 .sort_values("anomaly_score", ascending=False))

with tab4:
    st.line_chart(scored.pivot(index="year", columns="country", values="risk_index"))
    st.metric("Rank stability under random weights (Spearman)", cached_sensitivity(df))
    st.download_button("Download scored data (CSV) for Power BI/Excel",
                       scored.to_csv(index=False), "scored.csv", "text/csv")

with tab5:
    top = scored.groupby("country").risk_index.mean().sort_values(ascending=False)
    summary = {"top_risk": {"country": top.index[0], "risk_index": round(float(top.iloc[0]), 1)},
               "stability": stab_summary, "tests": tests,
               "n_anomalies": int(scored.is_anomaly.sum())}
    if st.button("Explain results"):
        text, source = llm.explain_results(summary)
        st.write(text); st.caption(f"Source: {source}")

    st.divider()
    q = st.text_input("Ask a question about the data (e.g. 'Which country has the highest average inflation?')")
    if q:
        sql, source = None, "gemini"
        try:
            sql = llm.question_to_sql(q)
        except Exception:
            sql, source = llm.rule_based_sql(q), "rule-based fallback"
        if sql is None:
            st.info("Couldn't answer that. Try asking about risk, inflation, growth or anomalies.")
        else:
            st.code(sql, language="sql"); st.caption(f"SQL source: {source}")
            try:
                st.dataframe(safety.safe_query(ro, sql))
            except safety.UnsafeSQL as e:
                st.error(f"Blocked: {e}")
            except Exception as e:
                st.error(f"Query failed: {e}")