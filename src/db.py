import duckdb, pandas as pd

DB_PATH = "data/analytics.duckdb"

def build_db(csv_path="data/clean.csv"):
    df = pd.read_csv(csv_path)
    con = duckdb.connect(DB_PATH)
    con.execute("CREATE OR REPLACE TABLE macro AS SELECT * FROM df")
    con.close()

def get_readonly_con():
    # read-only + no file access = first layer of SQL safety
    return duckdb.connect(DB_PATH, read_only=True,
                          config={"enable_external_access": False})

if __name__ == "__main__":
    build_db()
    con = get_readonly_con()
    print(con.execute("""
        SELECT country, COUNT(*) n, ROUND(AVG(gdp_growth),2) avg_growth,
               ROUND(AVG(inflation),2) avg_infl
        FROM macro GROUP BY country ORDER BY avg_growth DESC
    """).df())
    # window function (rolling 5-year average)
    print(con.execute("""
        SELECT country, year, gdp_growth,
               AVG(gdp_growth) OVER (PARTITION BY country ORDER BY year
                                     ROWS BETWEEN 4 PRECEDING AND CURRENT ROW) AS roll5
        FROM macro WHERE country='IND' ORDER BY year DESC LIMIT 5
    """).df())