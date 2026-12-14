import os, json
from dotenv import load_dotenv
from google import genai

load_dotenv()
MODEL = "gemini-3.5-flash-lite"    # if "model not found": check ai.google.dev/gemini-api/docs/models for a current free-tier name

SCHEMA = """Tables:
macro(country VARCHAR [ISO3 code e.g. 'IND'], year INT, gdp_growth DOUBLE, inflation DOUBLE,
      unemployment DOUBLE, current_account DOUBLE, investment DOUBLE, trade DOUBLE,
      private_credit DOUBLE, fx_change DOUBLE)
scored(country, year, risk_index DOUBLE [0-100, higher=riskier], anomaly_score DOUBLE, is_anomaly INT)"""

def _client():
    key = os.getenv("GEMINI_API_KEY")
    return genai.Client(api_key=key) if key else None

def _ask(prompt: str) -> str:
    c = _client()
    if c is None:
        raise RuntimeError("No API key")
    return c.models.generate_content(model=MODEL, contents=prompt).text.strip()

# ---------- 1. Explain results ----------
def explain_results(summary: dict) -> tuple[str, str]:
    prompt = f"""You are a business analyst. Using ONLY the JSON below, write a 4-bullet
explanation for a non-technical manager: (1) key finding, (2) highest-risk country/year,
(3) how reliable the model is, (4) one caveat. Max 90 words total. Do not invent numbers.

{json.dumps(summary, default=str)}"""
    try:
        return _ask(prompt), "gemini"
    except Exception:
        return rule_based_explanation(summary), "rule-based fallback"

def rule_based_explanation(s: dict) -> str:
    lines = []
    if "top_risk" in s:
        lines.append(f"- Highest average risk: {s['top_risk']['country']} (index {s['top_risk']['risk_index']}).")
    if "stability" in s:
        auc = s["stability"]["auc_mean"]
        lines.append(f"- Anomaly model AUC ≈ {auc} (std {s['stability']['auc_std']}); "
                     f"{'moderate' if auc >= .6 else 'weak'} signal against the proxy label.")
    if "tests" in s:
        p = s["tests"]["spearman_p"]
        lines.append(f"- Inflation–growth correlation {s['tests']['spearman_rho']} "
                     f"({'significant' if p < .05 else 'not significant'} at 5%).")
    lines.append("- Caveat: annual data, small sample, proxy labels.")
    return "\n".join(lines)

# ---------- 2. Natural language -> SQL ----------
def question_to_sql(question: str) -> str:
    prompt = f"""Convert the question to ONE DuckDB SELECT statement.
{SCHEMA}
Rules: output only raw SQL, no markdown, no explanation. Only SELECT. Only the tables above.
Question: {question}"""
    sql = _ask(prompt)
    return sql.replace("```sql", "").replace("```", "").strip()

def rule_based_sql(question: str) -> str | None:
    q = question.lower()
    if "highest risk" in q or "riskiest" in q:
        return "SELECT country, ROUND(AVG(risk_index),1) avg_risk FROM scored GROUP BY country ORDER BY avg_risk DESC"
    if "inflation" in q:
        return "SELECT country, ROUND(AVG(inflation),2) avg_inflation FROM macro GROUP BY country ORDER BY avg_inflation DESC"
    if "anomal" in q:
        return "SELECT country, year, ROUND(anomaly_score,3) score FROM scored WHERE is_anomaly=1 ORDER BY score DESC"
    if "growth" in q:
        return "SELECT country, ROUND(AVG(gdp_growth),2) avg_growth FROM macro GROUP BY country ORDER BY avg_growth DESC"
    return None