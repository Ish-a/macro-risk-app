from src.safety import validate_sql, UnsafeSQL

bad_queries = ["DROP TABLE macro", "SELECT 1; DELETE FROM macro",
               "SELECT * FROM read_csv('x.csv')", "UPDATE macro SET gdp_growth=0",
               "SELECT * FROM secret_table"]
for bad in bad_queries:
    try:
        validate_sql(bad)
        print("NOT BLOCKED:", bad)
    except UnsafeSQL:
        print("blocked OK:", bad)

print("good query ->", validate_sql("SELECT country, AVG(inflation) FROM macro GROUP BY country"))