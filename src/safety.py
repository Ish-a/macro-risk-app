import re, sqlglot
from sqlglot import exp

ALLOWED_TABLES = {"macro", "scored"}
BLOCKED = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|attach|detach|copy|pragma|install|"
    r"load|export|call|set|read_csv|read_parquet|read_json|glob|replace)\b", re.I)
MAX_ROWS = 1000

class UnsafeSQL(Exception):
    pass

def validate_sql(sql: str) -> str:
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise UnsafeSQL("Empty query.")
    if ";" in sql:
        raise UnsafeSQL("Multiple statements are not allowed.")
    if BLOCKED.search(sql):
        raise UnsafeSQL("Query contains a blocked keyword.")
    try:
        tree = sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        raise UnsafeSQL("Could not parse the SQL.")
    if not isinstance(tree, (exp.Select, exp.Union)):
        raise UnsafeSQL("Only SELECT queries are allowed.")
    ctes = {c.alias for c in tree.find_all(exp.CTE)}
    for t in tree.find_all(exp.Table):
        if t.name not in ALLOWED_TABLES | ctes:
            raise UnsafeSQL(f"Table '{t.name}' is not allowed.")
    if not tree.args.get("limit") and isinstance(tree, exp.Select):
        tree = tree.limit(MAX_ROWS)
    return tree.sql(dialect="duckdb")

def safe_query(con, sql: str):
    # cursor() gives each query its own safe handle on the shared connection
    return con.cursor().execute(validate_sql(sql)).df()