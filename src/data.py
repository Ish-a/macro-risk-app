import wbgapi as wb
import pandas as pd
import numpy as np

INDICATORS = {
    "NY.GDP.MKTP.KD.ZG": "gdp_growth",
    "FP.CPI.TOTL.ZG":    "inflation",
    "SL.UEM.TOTL.ZS":    "unemployment",
    "BN.CAB.XOKA.GD.ZS": "current_account",
    "NE.GDI.TOTL.ZS":    "investment",
    "NE.TRD.GNFS.ZS":    "trade",
    "FS.AST.PRVT.GD.ZS": "private_credit",
    "PA.NUS.FCRF":       "fx_rate",
}
COUNTRIES = ["IND","CHN","BRA","IDN","ZAF","MEX","TUR","USA","GBR","JPN"]

def download_raw() -> pd.DataFrame:
    df = wb.data.DataFrame(list(INDICATORS.keys()), COUNTRIES,
                           time=range(1995, 2024),
                           index=["economy", "time"], columns="series")
    df = df.reset_index().rename(columns={"economy": "country", "time": "year"})
    df["year"] = df["year"].astype(str).str.replace("YR", "").astype(int)
    return df.rename(columns=INDICATORS)

def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates(subset=["country", "year"]).sort_values(["country", "year"]).copy()
    # derived feature: exchange-rate change (depreciation) per country
    df["fx_change"] = df.groupby("country")["fx_rate"].pct_change() * 100
    df = df.drop(columns="fx_rate")
    num_cols = [c for c in df.columns if c not in ("country", "year")]
    # fill short gaps (max 2 years) within each country only - never across countries
    df[num_cols] = df.groupby("country")[num_cols].transform(
        lambda s: s.interpolate(limit=2, limit_area="inside"))
    return df.reset_index(drop=True)

def profile(df: pd.DataFrame, min_rows_per_country=25, min_rows_total=100) -> dict:
    feats = [c for c in df.columns if c not in ("country", "year")]
    rows_per_country = df.groupby("country").size()
    return {
        "n_rows": len(df),
        "n_duplicates": int(df.duplicated(subset=["country", "year"]).sum()),
        "missing_pct": (df[feats].isna().mean() * 100).round(1).to_dict(),
        "rows_per_country": rows_per_country.to_dict(),
        "sample_ok_total": len(df) >= min_rows_total,
        "countries_too_small": rows_per_country[rows_per_country < min_rows_per_country].index.tolist(),
    }

if __name__ == "__main__":
    raw = download_raw()
    raw.to_csv("data/raw.csv", index=False)
    print("RAW profile:", profile(raw))
    cleaned = clean(raw)
    cleaned.to_csv("data/clean.csv", index=False)
    print("CLEAN profile:", profile(cleaned))