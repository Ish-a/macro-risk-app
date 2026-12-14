Columns with the most missing data: private_credit (29 missing), current_account (10 missing). - in clean.csv

# Macro Risk App

A macroeconomic risk analytics app for 10 countries. It builds a risk index, flags unusual country-years, answers plain-English questions with SQL, and explains results in business language using Gemini, with a rule-based fallback.

## Screenshots

![alt text](image.png)
![alt text](image-1.png)

## Data

- Source: World Bank API
- Coverage: 8 indicators, 10 countries, 1995-2023
- Indicators: GDP growth, inflation, unemployment, current account, investment, trade, private credit, FX change
- Most missing data: `private_credit` (TODO rows), `current_account` (TODO rows)

## Methods

- **Gap filling:** gaps of up to 2 years are filled within each country
- **Querying:** DuckDB SQL
- **Regression:** OLS with robust standard errors and diagnostics
- **Forecasting:** ARIMA(1,0,1)
- **Hypothesis tests:** TODO list the tests you ran (for example, Spearman correlation of inflation and growth)
- **Anomaly detection:** Isolation Forest, tuned with Optuna (25 trials x 5 seeds)

### Risk index

TODO write the formula from your code. The index runs from 0 to 100, and higher means riskier.

| Component | Weight |
|---|---|
| TODO | TODO |

## Example SQL queries

Average risk by country:

```sql
SELECT country, ROUND(AVG(risk_index),1) AS avg_risk
FROM scored GROUP BY country ORDER BY avg_risk DESC;
```

Flagged anomalies:

```sql
SELECT country, year, ROUND(anomaly_score,3) AS score
FROM scored WHERE is_anomaly = 1 ORDER BY score DESC;
```

Average inflation by country:

```sql
SELECT country, ROUND(AVG(inflation),2) AS avg_inflation
FROM macro GROUP BY country ORDER BY avg_inflation DESC;
```

Average GDP growth by country:

```sql
SELECT country, ROUND(AVG(gdp_growth),2) AS avg_growth
FROM macro GROUP BY country ORDER BY avg_growth DESC;
```

## Safety design

- Only a single `SELECT` statement is allowed
- Table allow-list and row limit
- Read-only database connection with file access turned off
- Rule-based fallback if Gemini is unavailable

## Assumptions

- The stress label is a proxy
- Risk index weights are chosen by judgement
- Data is annual

## Limitations

- Small dataset (about 280 rows)
- Proxy labels are not real crisis events
- ARIMA order is fixed
- Some missing values are imputed
- LLMs can make mistakes. For explanations, Gemini is given only computed results

## How to run

Create a `.env` file in the project folder:

```
GEMINI_API_KEY=your_key_here
```

Then run:

```
pip install -r requirements.txt
python -m src.data
streamlit run app.py
```