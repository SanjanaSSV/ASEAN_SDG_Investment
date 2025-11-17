# =============================================
# Broadband × COVID → Education Resilience (ASEAN, 2015–2022)
# Author: Sanjana Vedula
# =============================================

# --- Imports ---
import pandas as pd
import numpy as np
import requests
from pathlib import Path

# Modeling & inference
import statsmodels.api as sm

# Viz
import matplotlib.pyplot as plt

import os


print("CWD:", os.getcwd())
# --- Global switches & helpers ---
USE_WINSOR = True  # use winsorized vars in cross-section if available

def col(name: str) -> str:
    """Return winsorized version if USE_WINSOR==True and <name>_w exists in cx."""
    try:
        return (name + "_w") if USE_WINSOR and (name + "_w") in cx.columns else name
    except NameError:
        # cx not defined yet; return raw
        return name



# --- Config ---
ASEAN = ['IDN','MYS','PHL','THA','VNM','SGP','KHM','LAO','MMR','BRN']
OECD_APAC = ['AUS','NZL','JPN','KOR']
SOUTH_ASIA = ['IND','BGD','PAK','LKA','NPL']
LAC_CORE = ['CHL','MEX','COL','PER','ARG','BRA','ECU','PAN']

# Use a diversified set to improve statistical power while keeping comparability
COUNTRY_SET = ASEAN + OECD_APAC + SOUTH_ASIA + LAC_CORE
START, END = 2015, 2022


# --- Helper: fetch World Bank series ---

from time import sleep

CACHE_DIR = Path("wdi_cache")
CACHE_DIR.mkdir(exist_ok=True)

def fetch_wb_series(iso3_list, indicator, start=START, end=END, use_cache=True):
    cache_path = CACHE_DIR / f"{indicator}_{start}_{end}.parquet"

    def tidy(js):
        df = pd.DataFrame(js[1])
        if df.empty:
            return pd.DataFrame(columns=["iso3","country","date",indicator])
        df["country"] = df["country"].apply(lambda x: x["value"] if isinstance(x, dict) else x)
        df = df[["countryiso3code","country","date","value"]].rename(
            columns={"countryiso3code":"iso3","value":indicator}
        )
        df["date"] = pd.to_numeric(df["date"], errors="coerce").astype("Int64")
        return df

    frames = []
    for iso in iso3_list:
        url = f"https://api.worldbank.org/v2/country/{iso}/indicator/{indicator}?format=json&per_page=20000&date={start}:{end}"
        success = False
        for attempt in range(3):
            try:
                r = requests.get(url, timeout=30)
                if r.status_code == 200:
                    js = r.json()
                    if len(js) >= 2 and js[1] is not None:
                        frames.append(tidy(js))
                    success = True
                    break
                sleep(1.2)
            except requests.RequestException:
                sleep(1.2 * (attempt + 1))
        if not success:
            print(f"⚠️ WB fetch failed after retries: {indicator} {iso}")

    frames = [f for f in frames if f is not None and not f.empty]
    if frames:
        out = pd.concat(frames, ignore_index=True)
        try:
            out.to_parquet(cache_path, index=False)
        except Exception:
            pass
        return out

    if use_cache and cache_path.exists():
        print(f"📦 Using cached WDI for {indicator} from {cache_path}")
        return pd.read_parquet(cache_path)

    print(f"❌ No data and no cache for {indicator}; returning empty frame.")
    return pd.DataFrame({
        "iso3": pd.Series(dtype="object"),
        "country": pd.Series(dtype="object"),
        "date": pd.Series(dtype="Int64"),
        indicator: pd.Series(dtype="float")
    })


# --- 1) Download core series ---
nenr      = fetch_wb_series(COUNTRY_SET, 'SE.SEC.NENR')
enrr      = fetch_wb_series(COUNTRY_SET, 'SE.SEC.ENRR')

fixed_bb  = fetch_wb_series(COUNTRY_SET, 'IT.NET.BBND.P2')
mobile_sub= fetch_wb_series(COUNTRY_SET, 'IT.CEL.SETS.P2')
net_users = fetch_wb_series(COUNTRY_SET, 'IT.NET.USER.ZS')

gdppc_ppp = fetch_wb_series(COUNTRY_SET, 'NY.GDP.PCAP.PP.KD')
elec      = fetch_wb_series(COUNTRY_SET, 'EG.ELC.ACCS.ZS')
urban     = fetch_wb_series(COUNTRY_SET, 'SP.URB.TOTL.IN.ZS')
fert      = fetch_wb_series(COUNTRY_SET, 'SP.DYN.TFRT.IN')
ed_spend  = fetch_wb_series(COUNTRY_SET, 'SE.XPD.TOTL.GD.ZS')
population= fetch_wb_series(COUNTRY_SET, 'SP.POP.TOTL')


# --- 2) Merge to panel ---
dfs = [nenr, enrr, fixed_bb, mobile_sub, net_users, gdppc_ppp, elec, urban, fert, ed_spend, population]
panel = None
for i, df in enumerate(dfs):
    if df is None or df.empty: 
        continue
    panel = df if panel is None else panel.merge(df, on=['iso3','country','date'], how='outer')

# Keep selected countries, filter years
panel = panel[panel['iso3'].isin(COUNTRY_SET) & panel['date'].between(START, END)].copy()



# ✅ Guard: make sure the World Bank merge produced rows
assert panel.shape[0] > 0, "World Bank pulls merged to an empty panel — check connectivity or indicator codes."


# --- 3) Bring in OxCGRT C1_School closing (global, daily) and aggregate to annual severity ---

from io import BytesIO

def fetch_oxcgrt_daily(cache_path=Path("oxcgrt_daily.csv")):
    """
    Pull the OxCGRT *daily* dataset and cache it.
    We only keep CountryCode, Date, C1_School closing.
    """
    # Working raw URL (repo moved to 'main')
    url = "https://github.com/OxCGRT/covid-policy-tracker/raw/main/data/OxCGRT_latest.csv"
    cols_needed = ["CountryCode", "Date", "C1_School closing"]

    # Try cache first
    if cache_path.exists():
        try:
            df_cached = pd.read_csv(cache_path, usecols=cols_needed, low_memory=False)
            return df_cached
        except Exception:
            pass  # if cache corrupt, re-download

    print("Downloading OxCGRT latest (daily) from:", url)
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    df = pd.read_csv(BytesIO(r.content), low_memory=False)

    # Subset here to reduce memory
    missing_cols = [c for c in cols_needed if c not in df.columns]
    if missing_cols:
        raise ValueError(f"OxCGRT: expected columns {cols_needed} but missing {missing_cols}")

    df = df[cols_needed].copy()
    df.to_csv(cache_path, index=False)
    return df

# Fetch + parse
ox = fetch_oxcgrt_daily()

# Parse date and ISO3
# OxCGRT uses YYYYMMDD integers/strings; coerce safely
ox["Date"] = ox["Date"].astype(str).str.strip()
ox["date_dt"] = pd.to_datetime(ox["Date"], format="%Y%m%d", errors="coerce")
ox["year"] = ox["date_dt"].dt.year
ox["iso3"] = ox["CountryCode"].astype(str).str.upper().str.strip()

# Restrict to our countries + study window
ox = ox[ox["iso3"].isin(COUNTRY_SET) & ox["year"].between(START, END)].copy()

# Clean the policy value:
# OxCGRT codes: 0..3 are valid, -1 means no data -> set to NaN
ox["c1"] = pd.to_numeric(ox["C1_School closing"], errors="coerce")
ox.loc[ox["c1"] < 0, "c1"] = np.nan

# Convert to [0,1] closure severity and aggregate to annual mean
ox["closure_share"] = (ox["c1"] / 3.0).clip(lower=0, upper=1)

closures_agg = (
    ox.dropna(subset=["closure_share"])
      .groupby(["iso3", "year"], as_index=False)["closure_share"]
      .mean()
      .rename(columns={"year": "date"})
)

print("OxCGRT aggregated coverage — years:", sorted(closures_agg["date"].unique()))
print("OxCGRT aggregated coverage — iso3 (sample):", sorted(closures_agg["iso3"].unique())[:15], "...")

# Merge to panel
panel = panel.merge(closures_agg, on=["iso3","date"], how="left")

# Pre-COVID years set to zero to keep them in sample
mask_pre = panel["date"] <= 2019
panel.loc[mask_pre, "closure_share"] = panel.loc[mask_pre, "closure_share"].fillna(0.0)

# Leave 2020–2022 missing if OxCGRT truly missing (we’ll filter later)



# --- 4) Clean, transform, and construct lags ---
panel.sort_values(['iso3','date'], inplace=True)

# Guard against non-positive values before log
panel.loc[panel['NY.GDP.PCAP.PP.KD'] <= 0, 'NY.GDP.PCAP.PP.KD'] = np.nan
panel['ln_gdppc_ppp'] = np.log(panel['NY.GDP.PCAP.PP.KD'])

# Rename FIRST so lags get readable names (includes ENRR now)
panel.rename(columns={
    'SE.SEC.NENR'      : 'nenr',
    'SE.SEC.ENRR'      : 'enrr',
    'SE.SEC.UNER.ZS'   : 'oos_rate',
    'IT.NET.BBND.P2'   : 'fixed_bb',
    'IT.CEL.SETS.P2'   : 'mobile_subs',
    'IT.NET.USER.ZS'   : 'net_users',
    'EG.ELC.ACCS.ZS'   : 'electricity',
    'SP.URB.TOTL.IN.ZS': 'urban',
    'SP.DYN.TFRT.IN'   : 'fertility',
    'SE.XPD.TOTL.GD.ZS': 'edu_spend_gdp'
}, inplace=True)
# --- Make broadband series usable: within-country interpolation + back/forward fill ---
# Interpolate within country, and keep index alignment safe with .transform (not .apply)
for bbvar in ["fixed_bb", "mobile_subs", "net_users"]:
    if bbvar in panel.columns:
        panel[bbvar] = (
            panel.groupby("iso3")[bbvar]
                 .transform(lambda s: s.interpolate(limit_direction="both"))
        )



# Create LAGS using the renamed columns
for v in ['fixed_bb', 'mobile_subs', 'net_users', 'edu_spend_gdp', 'ln_gdppc_ppp']:
    if v in panel.columns:
        panel[f'{v}_L1'] = panel.groupby('iso3')[v].shift(1)

# --- Combine ENRR + NENR for smoother coverage ---
panel["enroll"] = panel[["nenr", "enrr"]].mean(axis=1, skipna=True)
outcome = "enroll"

# --- Define Post-COVID dummy for difference-in-differences setup ---
panel["postcovid"] = (panel["date"] >= 2020).astype(int)

# --- Compute growth (alternative resilience metric) ---
panel["growth"] = panel.groupby("iso3")[outcome].pct_change(fill_method=None)

# --- Choose main DV (try growth first, fallback to deviation from baseline) ---
if panel["growth"].notna().sum() >= 0.6 * panel[outcome].notna().sum():
    dv = "growth"
    print("Using outcome: GROWTH rate of enrollment (preferred)")
else:
    panel["_baseline"] = panel.groupby("iso3")[outcome].transform(
        lambda s: s.loc[panel.loc[s.index, 'date'] <= 2019].mean()
    )
    panel["y_dev"] = panel[outcome] - panel["_baseline"]
    dv = "y_dev"
    print("Using outcome: deviation from baseline (fallback)")

# --- Basic check ---
print("DV coverage (non-null):", panel[dv].notna().sum())



# --- 5) Analysis sample and variable prep ---
core_needed = [dv, "postcovid"]
sample = panel.dropna(subset=core_needed).copy()

# Create lag variables for broadband and GDP
for v in ["fixed_bb", "mobile_subs", "net_users", "ln_gdppc_ppp"]:
    if v in sample.columns:
        sample[f"{v}_L1"] = sample.groupby("iso3")[v].shift(1)

# Pick the broadband treatment variable with best coverage
treat_candidates = ["fixed_bb_L1", "mobile_subs_L1", "net_users_L1"]
treat = next((t for t in treat_candidates if t in sample.columns and sample[t].notna().sum() >= 30), None)
print("Using treatment:", treat)
assert treat is not None, "No viable broadband proxy found."

# --- 6) Build panel index and ensure proper sorting ---
sample = sample.set_index(["iso3", "date"]).sort_index()
sample["trend"] = sample.groupby(level=0).cumcount()

# --- Quick diagnostic check on closure variation ---
print("\n=== Closure-share (OxCGRT) diagnostic ===")
print(panel.loc[panel["date"].between(2020, 2022)]
          .groupby("iso3")["closure_share"]
          .agg(["mean","std","min","max"])
          .sort_values("std"))

# Identify which countries have identical closure severity across 2020–22
identical = (
    panel.loc[panel["date"].between(2020, 2022)]
         .groupby("iso3")["closure_share"]
         .nunique() == 1
)
print("Countries with flat closure severity (2020–22):",
      identical[identical].index.tolist())
print("================================================\n")

# --- 7) Cross-sectional analysis: Broadband × COVID Enrollment Drop ---

# A) Build cross-sectional "COVID drop" dataset
def robust_pre_mean(df, val_col, id_col="iso3", year_col="date"):
    pre = df[df[year_col] <= 2019].copy()
    m = pre[pre[year_col].between(2017, 2019)]
    g = m.groupby(id_col)[val_col].mean().rename(f"{val_col}_pre_main").to_frame()
    m2 = pre[pre[year_col].between(2018, 2019)]
    g2 = m2.groupby(id_col)[val_col].mean().rename(f"{val_col}_pre_fb").to_frame()
    g3 = pre.groupby(id_col)[val_col].mean().rename(f"{val_col}_pre_any").to_frame()
    base = g.join(g2, how="outer").join(g3, how="outer")
    base[f"{val_col}_baseline"] = (
        base[f"{val_col}_pre_main"]
        .combine_first(base[f"{val_col}_pre_fb"])
        .combine_first(base[f"{val_col}_pre_any"])
    )
    return base[[f"{val_col}_baseline"]].reset_index()

# 1) Pre-COVID baseline for enrollment
enroll_base = robust_pre_mean(panel, "enroll")
panel = panel.merge(enroll_base, on="iso3", how="left")
panel["_baseline_enroll"] = panel["enroll_baseline"]

# 2) Mean growth 2020–21
g2020_21 = (
    panel.loc[panel["date"].isin([2020, 2021])]
         .groupby("iso3")["growth"]
         .mean()
         .rename("growth2020_21")
         .reset_index()
)

# 3) Build 2020/2021 rows with covariates
drops = (
    panel.loc[panel["date"].isin([2020, 2021]),
              ["iso3","country","date","enroll","_baseline_enroll",
               "fixed_bb","mobile_subs","net_users",
               "ln_gdppc_ppp","electricity","urban","fertility","edu_spend_gdp",
               "closure_share"]]
    .merge(g2020_21, on="iso3", how="left")
    .copy()
)
drops["drop_enroll"] = drops["enroll"] - drops["_baseline_enroll"]

# 4) Pre-2019 averages for regressors
def make_pre_averages(df):
    ordered = ["fixed_bb","mobile_subs","net_users",
               "ln_gdppc_ppp","electricity","urban","fertility","edu_spend_gdp","SP.POP.TOTL"]
    def win_avg(a,b):
        m = df["date"].between(a,b)
        return (df.loc[m, ["iso3"] + ordered]
                .groupby("iso3").mean())
    pre_main = win_avg(2017,2019)
    pre_fb   = win_avg(2018,2019)
    pre_any  = (df[df["date"]<=2019]
                .groupby("iso3")[ordered]
                .mean())
    # enforce same column order before combine_first
    pre = pre_main[ordered].combine_first(pre_fb[ordered]).combine_first(pre_any[ordered])
    pre.columns = ["fixed_bb_pre","mobile_subs_pre","net_users_pre",
                   "ln_gdppc_ppp_pre","electricity_pre","urban_pre","fertility_pre","edu_spend_pre","population_pre"]
    pre = pre.reset_index()
    bb_nonmiss = pre[["fixed_bb_pre","mobile_subs_pre","net_users_pre"]].notna().sum(axis=1)
    pre = pre.loc[bb_nonmiss > 0].copy()
    return pre


pre_avgs = make_pre_averages(panel)
drops = drops.merge(pre_avgs, on="iso3", how="inner")

# 5) Filter to 2020 cross-section
year_slice = 2020
cx = drops.loc[drops["date"] == year_slice].copy()
cx = cx[cx["closure_share"].notna()].copy()
cx["w"] = cx["population_pre"] / cx["population_pre"].mean()

# Z-score broadband proxies
for c in ["fixed_bb_pre","mobile_subs_pre","net_users_pre"]:
    if c in cx.columns:
        mu, sd = cx[c].mean(), cx[c].std()
        if pd.notna(sd) and sd > 0:
            cx[c + "_z"] = (cx[c] - mu) / sd


# === Coverage diagnostics (keep) ===
print("\n=== Coverage check: pre-averaged broadband (post-impute) ===")
cols = ["iso3","country","fixed_bb_pre","mobile_subs_pre","net_users_pre"]
print(cx[cols])
print("Non-missing counts:", cx[["fixed_bb_pre","mobile_subs_pre","net_users_pre"]].notna().sum().to_dict())
print("\n=== Coverage in CX (actual regression sample) ===")
print(cx[["iso3","country","growth2020_21","drop_enroll","closure_share"]])

# --- Build SES index to tame multicollinearity ---
for c in ["ln_gdppc_ppp_pre","electricity_pre","urban_pre"]:
    if c in cx.columns:
        mu, sd = cx[c].mean(), cx[c].std()
        if pd.notna(sd) and sd > 0:
            cx[c + "_z"] = (cx[c] - mu) / sd
cx["SES_index"] = cx[[c for c in ["ln_gdppc_ppp_pre_z","electricity_pre_z","urban_pre_z"] if c in cx.columns]].mean(axis=1)

# Region fixed effects
def region_of(i):
    if i in ASEAN: return "ASEAN"
    if i in SOUTH_ASIA: return "SOUTH_ASIA"
    if i in OECD_APAC: return "OECD_APAC"
    if i in LAC_CORE: return "LAC"
    return "OTHER"
cx["region"] = cx["iso3"].map(region_of)
cx["ASEAN_dummy"] = (cx["region"] == "ASEAN").astype(float)

# Standardize broadband proxies for comparability (if not already)
for c in ["fixed_bb_pre","mobile_subs_pre","net_users_pre"]:
    if c in cx.columns and (c + "_z") not in cx.columns:
        mu, sd = cx[c].mean(), cx[c].std()
        if pd.notna(sd) and sd > 0:
            cx[c + "_z"] = (cx[c] - mu) / sd
# --- Winsorize outliers (2%) for robustness ---
def winsorize(s, p=0.02):
    lo, hi = s.quantile(p), s.quantile(1-p)
    return s.clip(lo, hi)

for v in ["drop_enroll", "growth2020_21",
          "fixed_bb_pre_z","mobile_subs_pre_z","net_users_pre_z",
          "ln_gdppc_ppp_pre_z","closure_share"]:
    if v in cx.columns:
        cx[v + "_w"] = winsorize(cx[v])


# --- Core regression with SES, region FE, and closure control (NUMERIC-SAFE) ---
def run_cross(bb_col, outcome="drop_enroll"):
    global col
    # Make sure the broadband column exists
    if bb_col not in cx.columns:
        print(f"[CROSS] Missing column: {bb_col}")
        return None

    # Region dummies
    reg_dum_all = pd.get_dummies(cx["region"], prefix="reg", drop_first=True)

        # Assemble base frame (winsor-aware via col())
    need = ["iso3", "country", "w", "SES_index", col("closure_share"), col(bb_col), col(outcome)]
    base = pd.concat([cx[need].copy(), reg_dum_all], axis=1)

    # Drop rows with NAs in anything we’ll use
    use = base.dropna().copy()
    if use.empty:
        print(f"[CROSS] No data for {bb_col} with outcome={outcome}")
        return None

    # Build y, X, weights and FORCE numeric (and finite)
    y = pd.to_numeric(use[col(outcome)], errors="coerce")
    reg_cols = [c for c in reg_dum_all.columns if c in use.columns]
    X = use[[col(bb_col), "SES_index", col("closure_share")] + reg_cols].apply(pd.to_numeric, errors="coerce")
    w = pd.to_numeric(use["w"], errors="coerce")

    # Ban infinities
    X = X.replace([np.inf, -np.inf], np.nan)
    y = y.replace([np.inf, -np.inf], np.nan)
    w = w.replace([np.inf, -np.inf], np.nan)

    # Final NA filter after coercion
    keep_mask = y.notna() & X.notna().all(axis=1) & w.notna()
    y = y.loc[keep_mask].astype(float)
    X = X.loc[keep_mask].astype(float)
    w = w.loc[keep_mask].astype(float)

    if len(y) < 5:
        print(f"[CROSS] Too few observations after cleaning for {bb_col} → {outcome} ({len(y)} obs).")
        return None

    # Add constant and fit WLS (HC3) — KEEP AS PANDAS to preserve column names
    X = sm.add_constant(X, has_constant="add").astype(float)
    # Defensive weight fallback
    if "w" not in use.columns or not np.isfinite(use["w"]).all():
        use["w"] = 1.0
    w = use["w"].astype(float)

    model = sm.WLS(y.astype(float), X, weights=w.astype(float))
    res = model.fit(cov_type="HC3")

    print("\n" + "="*70)
    print(f"[CROSS 2020] {outcome} ~ {bb_col} + SES + closure + region FE (WLS, HC3)")
    print(res.summary())

    # --- Name-safe extraction ---
    if col(bb_col) in res.params.index:
        b  = res.params[col(bb_col)]
        se = res.bse[col(bb_col)]
        p  = res.pvalues[col(bb_col)]
        print(f"INTERP: +1 SD in {bb_col} ↦ {b:.3f} change in {outcome} (SE={se:.3f}, p={p:.3f}).")
    else:
        print(f"[CROSS] Couldn't find coefficient for {bb_col} in results columns: {list(res.params.index)}")

    # Fitted line (controls at mean; region = base category) with guard
    x_min, x_max = X[col(bb_col)].min(), X[col(bb_col)].max()
    if (not np.isfinite(x_min)) or (not np.isfinite(x_max)) or (x_min == x_max):
        print(f"[PLOT] Skipping fitted line: insufficient variation in {bb_col}.")
        return use, res

    ctrl_means = {
        "SES_index": X["SES_index"].mean(),
        col("closure_share"): X[col("closure_share")].mean(),
    }
    grid = np.linspace(x_min, x_max, 50)
    Xline = pd.DataFrame({
        col(bb_col): grid,
        "SES_index": ctrl_means["SES_index"],
        col("closure_share"): ctrl_means[col("closure_share")],
    })
    for c in reg_cols:  # set all region dummies to 0 (baseline region)
        Xline[c] = 0.0
    Xline = sm.add_constant(Xline, has_constant="add")
    yline = res.predict(Xline)


    fig, ax = plt.subplots()
    ax.scatter(X[col(bb_col)], y, s=20*np.sqrt(w / max(w.mean(), 1e-9)), alpha=0.75)
    ax.plot(grid, yline)
    ax.set_title(f"{outcome} vs {bb_col} (controls at mean, region FE)")
    ax.set_xlabel(bb_col); ax.set_ylabel(outcome)
    plt.tight_layout(); plt.show(block=True)


    return use, res
def run_cross_min(bb_col, outcome="drop_enroll"):
    # Lean spec: broadband + GDP (SES) + closures. OLS with HC3.
    bb = col(bb_col)
    cl = col("closure_share")
    yname = col(outcome)

    need = ["iso3", "country", bb, "ln_gdppc_ppp_pre_z", cl, yname]
    use = cx[need].dropna().copy()
    if use.empty:
        print(f"[CROSS-MIN] No data for {bb_col} → {outcome}")
        return None

    y = use[yname].astype(float)
    X = sm.add_constant(use[[bb, "ln_gdppc_ppp_pre_z", cl]].astype(float))
    res = sm.OLS(y, X).fit(cov_type="HC3")

    print("\n" + "=" * 70)
    print(f"[CROSS-MIN 2020] {outcome} ~ {bb_col} + ln_gdppc_ppp_pre_z + closure_share  (OLS, HC3)")
    print(res.summary())

    # --- D) Broadband × Closure moderation test (winsor-consistent) ---
    int_col = f"{bb}_x_{cl}"
    cx[int_col] = cx[bb] * cx[cl]

    need_int = ["iso3", "country", bb, cl, int_col, "ln_gdppc_ppp_pre_z", yname]
    use_int = cx[need_int].dropna().copy()
    if use_int.empty:
        print(f"[CROSS-MIN×] No data for {bb_col}×closure interaction.")
    else:
        yi = use_int[yname].astype(float)
        Xi = sm.add_constant(use_int[[bb, cl, int_col, "ln_gdppc_ppp_pre_z"]].astype(float))
        res_int = sm.OLS(yi, Xi).fit(cov_type="HC3")

        print("\n" + "-"*65)
        print(f"[CROSS-MIN×] {outcome} ~ {bb_col} * closure_share + ln_gdppc_ppp_pre_z (OLS, HC3)")
        print(res_int.summary())

        if int_col in res_int.params.index:
            b_int = res_int.params[int_col]
            se_int = res_int.bse[int_col]
            p_int = res_int.pvalues[int_col]
            direction = "cushioned" if (b_int > 0 and "growth" in outcome) or (b_int < 0 and "drop" in outcome) else "amplified"
            print(f"INTERP: Broadband–closure interaction ({int_col}) = {b_int:.3f} (SE={se_int:.3f}, p={p_int:.3f}) → impact {direction}.")

    # Interpretation line for main effect
    if bb in res.params.index:
        b = res.params[bb]; se = res.bse[bb]
        print(f"Interp: +1 SD in {bb_col} → {b:.3f} change in {outcome} (SE={se:.3f}).")
        if "growth" in outcome:
            print(f"≈ {b * 100:.1f}% change in enrollment growth post-COVID.")
    else:
        print(f"[CROSS-MIN] '{bb}' coefficient not in result index: {list(res.params.index)}")

    return use, res


def run_cross_asean_het(bb_col, outcome="drop_enroll"):
    bb = col(bb_col)
    cl = col("closure_share")
    yname = col(outcome)

    int_asean = f"{bb}_x_ASEAN"
    cx[int_asean] = cx[bb] * cx["ASEAN_dummy"]

    need = ["iso3","country", bb, "ASEAN_dummy", int_asean, "ln_gdppc_ppp_pre_z", cl, yname]
    use = cx[need].dropna().copy()
    if use.empty:
        print(f"[ASEAN-HET] No data for {bb_col} → {outcome}")
        return None

    y = use[yname].astype(float)
    X = sm.add_constant(use[[bb,"ASEAN_dummy",int_asean,"ln_gdppc_ppp_pre_z", cl]].astype(float))
    res = sm.OLS(y, X).fit(cov_type="HC3")

    print("\n" + "-"*65)
    print(f"[ASEAN-HET] {outcome} ~ {bb_col} * ASEAN + ln_gdppc_ppp_pre_z + closure (OLS, HC3)")
    print(res.summary())
    return use, res




# --- Run all broadband variants with two outcomes ---
broadband_cols = [c for c in ["fixed_bb_pre_z", "mobile_subs_pre_z", "net_users_pre_z"] if c in cx.columns]
outcomes = ["drop_enroll", "growth2020_21"]
cross_runs = {}

for bb in broadband_cols:
    for yvar in outcomes:
        print("\n" + "#"*80)
        print(f"Running {bb} → {yvar}")
        out = run_cross(bb, outcome=yvar)
        if out:
            cross_runs[f"{bb}→{yvar}"] = out
for bb in broadband_cols:
    for yvar in outcomes:
        print("\n" + "#"*80)
        print(f"[LEAN] Running {bb} → {yvar}")
        _ = run_cross_min(bb, outcome=yvar)
if not cross_runs:
    print("[CROSS] No successful runs — likely missing outcomes or broadband proxies after cleaning.")
for bb in broadband_cols:
    for yvar in outcomes:
        _ = run_cross_asean_het(bb, outcome=yvar)

# --- 8) Panel diff-in-diff: broadband_pre × Post with country & year FE ---

# Pre-COVID broadband level (2017–2019 mean; fallback to any ≤2019)
def pre_mean(series):
    return series.mean()

bb_pre = (
    panel[panel["date"] <= 2019]
      .groupby("iso3")[["fixed_bb","mobile_subs","net_users"]]
      .mean()
      .rename(columns={"fixed_bb": "fixed_bb_pre_lvl",
                       "mobile_subs":"mobile_subs_pre_lvl",
                       "net_users":"net_users_pre_lvl"})
      .reset_index()
)

p = panel.merge(bb_pre, on="iso3", how="left").copy()

# Standardize using pre-2019 only to avoid post-treatment contamination.
for c in ["fixed_bb_pre_lvl","mobile_subs_pre_lvl","net_users_pre_lvl"]:
    mu = p.loc[p["date"] <= 2019, c].mean()
    sd = p.loc[p["date"] <= 2019, c].std()
    if pd.notna(sd) and sd > 0:
        p[c + "_z"] = (p[c] - mu) / sd



# Interaction(s)
p["post"] = (p["date"] >= 2020).astype(int)
p["mb_pre_z_x_post"] = p["mobile_subs_pre_lvl_z"] * p["post"]
p["fb_pre_z_x_post"] = p["fixed_bb_pre_lvl_z"] * p["post"]
p["nu_pre_z_x_post"] = p["net_users_pre_lvl_z"] * p["post"]

# Outcome = growth (already computed). Drop rows missing growth and pre levels
did = p.dropna(subset=["growth", "mobile_subs_pre_lvl_z"]).copy()

# Country and year fixed effects via dummies
iso_dum  = pd.get_dummies(did["iso3"], prefix="iso", drop_first=True)
year_dum = pd.get_dummies(did["date"], prefix="yr", drop_first=True)

X = pd.concat([did[["mb_pre_z_x_post"]], iso_dum, year_dum], axis=1)
X = sm.add_constant(X, has_constant="add")
y = did["growth"]

# Cluster-robust SE at the country level
clusters = did["iso3"]
did_model = sm.OLS(y, X)
did_res = did_model.fit(cov_type="cluster", cov_kwds={"groups": clusters})

print("\n" + "="*70)
print("[DID] growth_it ~ (mobile_subs_pre_z × post_t) + iso FE + year FE  (clustered by iso3)")
print(did_res.summary())
b    = did_res.params["mb_pre_z_x_post"] if "mb_pre_z_x_post" in did_res.params.index else np.nan
se   = did_res.bse["mb_pre_z_x_post"]    if "mb_pre_z_x_post"    in did_res.bse.index    else np.nan
pval = did_res.pvalues["mb_pre_z_x_post"]if "mb_pre_z_x_post"    in did_res.pvalues.index else np.nan
print(f"INTERP (DID): +1 SD in pre-COVID mobile subs implies {b:.3f} change in growth post-2020 (SE={se:.3f}, p={pval:.3f}).")
# --- E) DiD extended model: add time-varying confounders (closure_share, edu_spend_gdp) ---
did = p.dropna(subset=["growth", "mobile_subs_pre_lvl_z", "closure_share"]).copy()

# Fixed effects
iso_dum  = pd.get_dummies(did["iso3"], prefix="iso", drop_first=True)
year_dum = pd.get_dummies(did["date"], prefix="yr", drop_first=True)

# Add time-varying covariates
X = pd.concat([
    did[["mb_pre_z_x_post", "closure_share", "edu_spend_gdp"]],
    iso_dum, year_dum
], axis=1)

X = sm.add_constant(X, has_constant="add")
y = did["growth"]

did_model = sm.OLS(y, X)
did_res = did_model.fit(cov_type="cluster", cov_kwds={"groups": did["iso3"]})

print("\n" + "="*70)
print("[DID EXTENDED] growth_it ~ (mobile_subs_pre_z × post_t) + closure + edu_spend_gdp + iso FE + year FE")
print(did_res.summary())

b_ext    = did_res.params.get("mb_pre_z_x_post", np.nan)
se_ext   = did_res.bse.get("mb_pre_z_x_post", np.nan)
pval_ext = did_res.pvalues.get("mb_pre_z_x_post", np.nan)
print(f"INTERP (DID EXTENDED): +1 SD in pre-COVID mobile subs implies {b_ext:.3f} change in growth post-2020 "
      f"(SE={se_ext:.3f}, p={pval_ext:.3f}) after controlling for closures and edu_spend.")
# --- F) DiD pre-trend placebo (credibility check; expect no effect) ---
# Use only pre-COVID years; create a fake cutoff in 2019
pre = p.loc[p["date"].between(2017, 2019)].copy()
pre = pre.dropna(subset=["growth", "mobile_subs_pre_lvl_z"])

if pre.empty or pre["iso3"].nunique() < 5 or pre["date"].nunique() < 2:
    print("[PLACEBO] Not enough pre-COVID data for a pre-trend placebo.")
else:
    # Fake treatment indicator in 2019
    pre["pre_post"] = (pre["date"] >= 2019).astype(int)
    pre["mb_pre_z_x_prepost"] = pre["mobile_subs_pre_lvl_z"] * pre["pre_post"]

    # Country and year fixed effects
    iso_dum_p  = pd.get_dummies(pre["iso3"], prefix="iso", drop_first=True)
    year_dum_p = pd.get_dummies(pre["date"], prefix="yr", drop_first=True)

    Xp = pd.concat([pre[["mb_pre_z_x_prepost"]], iso_dum_p, year_dum_p], axis=1)
    Xp = sm.add_constant(Xp, has_constant="add")
    yp = pre["growth"]

    placebo = sm.OLS(yp, Xp).fit(cov_type="cluster", cov_kwds={"groups": pre["iso3"]})

    print("\n" + "="*70)
    print("[PLACEBO pre-trend] growth_it ~ (mobile_subs_pre_z × fake_post_2019) + iso FE + year FE")
    print(placebo.summary())

    coef_p = placebo.params["mb_pre_z_x_prepost"] if "mb_pre_z_x_prepost" in placebo.params.index else np.nan
    pval_p = placebo.pvalues["mb_pre_z_x_prepost"] if "mb_pre_z_x_prepost" in placebo.pvalues.index else np.nan
    print(f"INTERP (PLACEBO): interaction={coef_p:.3f}, p={pval_p:.3f} — should be NOT significant if DiD is credible.")
# --- G) DiD with country-specific linear trends (unit trends) ---
# Adds a linear time trend for each country to relax parallel trends.
# Safe even with country & year FE (not collinear): trend varies within-country over time.

# ensure sorted then build per-country trend on the *p* panel
p = p.sort_values(["iso3", "date"]).copy()
p["ctry_trend"] = p.groupby("iso3").cumcount()

# analysis sample with time-varying controls
did_tr = p.dropna(subset=["growth", "mobile_subs_pre_lvl_z", "closure_share"]).copy()

# fixed effects
iso_dum_tr  = pd.get_dummies(did_tr["iso3"], prefix="iso", drop_first=True)
year_dum_tr = pd.get_dummies(did_tr["date"], prefix="yr", drop_first=True)

# design matrix: interaction + time-varying controls + unit trend + FE
Xtr = pd.concat([
    did_tr[["mb_pre_z_x_post", "closure_share", "edu_spend_gdp", "ctry_trend"]],
    iso_dum_tr, year_dum_tr
], axis=1)
Xtr = sm.add_constant(Xtr, has_constant="add")
ytr = did_tr["growth"]

did_tr_model = sm.OLS(ytr, Xtr)
did_tr_res = did_tr_model.fit(cov_type="cluster", cov_kwds={"groups": did_tr["iso3"]})

print("\n" + "="*70)
print("[DID + UNIT TRENDS] growth_it ~ (mobile_subs_pre_z × post_t) + closure + edu_spend + country FE + year FE + country trends")
print(did_tr_res.summary())

name = "mb_pre_z_x_post"
b_tr    = did_tr_res.params[name]  if name in did_tr_res.params.index  else np.nan
se_tr   = did_tr_res.bse[name]     if name in did_tr_res.bse.index     else np.nan
pval_tr = did_tr_res.pvalues[name] if name in did_tr_res.pvalues.index else np.nan
print(f"INTERP (DID + UNIT TRENDS): +1 SD in pre-COVID mobile subs ⇒ {b_tr:.3f} change in growth post-2020 "
      f"(SE={se_tr:.3f}, p={pval_tr:.3f}) after adding country-specific trends.")
# --- G.1) ASEAN-only DiD + trends (policy-relevant robustness) ---
asean_iso = set(ASEAN)
did_asean = did_tr[did_tr["iso3"].isin(asean_iso)].copy()

if did_asean["iso3"].nunique() >= 6 and did_asean["date"].nunique() >= 4:
    iso_dum_a  = pd.get_dummies(did_asean["iso3"], prefix="iso", drop_first=True)
    year_dum_a = pd.get_dummies(did_asean["date"], prefix="yr", drop_first=True)

    Xa = pd.concat([did_asean[["mb_pre_z_x_post","closure_share","edu_spend_gdp","ctry_trend"]], iso_dum_a, year_dum_a], axis=1)
    Xa = sm.add_constant(Xa, has_constant="add")
    ya = did_asean["growth"]

    did_a = sm.OLS(ya, Xa).fit(cov_type="cluster", cov_kwds={"groups": did_asean["iso3"]})
    print("\n" + "="*70)
    print("[DID ASEAN-ONLY + TRENDS]")
    print(did_a.summary())
else:
    print("[DID ASEAN-ONLY] Not enough time/country variation.")
# --- G.2) DID × closure moderation (panel) ---
p["mbpre_z_x_post_x_closure"] = p["mb_pre_z_x_post"] * p["closure_share"]
did_c = p.dropna(subset=["growth","mobile_subs_pre_lvl_z","closure_share"]).copy()
iso_d_c = pd.get_dummies(did_c["iso3"], drop_first=True)
yr_d_c  = pd.get_dummies(did_c["date"], drop_first=True)
Xc = pd.concat([did_c[["mb_pre_z_x_post","closure_share","mbpre_z_x_post_x_closure","edu_spend_gdp"]], iso_d_c, yr_d_c], axis=1)
Xc = sm.add_constant(Xc, has_constant="add")
yc = did_c["growth"]
did_c_res = sm.OLS(yc, Xc).fit(cov_type="cluster", cov_kwds={"groups": did_c["iso3"]})
print("\n[DID × CLOSURE INTERACTION]")
print(did_c_res.summary())

# --- H) Sensitivity: alternative DV (level deviation from baseline) ---
# Instead of enrollment growth, use deviation from pre-COVID baseline enrollment.
# Checks whether the DiD effect is robust when growth is noisy or volatile.

print("\n" + "="*70)
print("[SENSITIVITY] Using enrollment deviation from baseline as DV")

# 1) Compute pre-COVID baseline per country
panel["_baseline"] = panel.groupby("iso3")["enroll"].transform(
    lambda s: s.loc[panel.loc[s.index, "date"] <= 2019].mean()
)
panel["y_dev"] = panel["enroll"] - panel["_baseline"]

# 2) Merge pre-COVID broadband averages again
p2 = panel.merge(bb_pre, on="iso3", how="left").copy()

# Recreate standardized pre-levels and interactions
for c in ["fixed_bb_pre_lvl", "mobile_subs_pre_lvl", "net_users_pre_lvl"]:
    mu = p2.loc[p2["date"] <= 2019, c].mean()
    sd = p2.loc[p2["date"] <= 2019, c].std()
    if pd.notna(sd) and sd > 0:
        p2[c + "_z"] = (p2[c] - mu) / sd

p2["post"] = (p2["date"] >= 2020).astype(int)
p2["mb_pre_z_x_post"] = p2["mobile_subs_pre_lvl_z"] * p2["post"]

# 3) Drop missing values
did_dev = p2.dropna(subset=["y_dev", "mobile_subs_pre_lvl_z", "closure_share"]).copy()

# 4) Add country and year fixed effects + controls
iso_dum_dev  = pd.get_dummies(did_dev["iso3"], prefix="iso", drop_first=True)
year_dum_dev = pd.get_dummies(did_dev["date"], prefix="yr", drop_first=True)

X_dev = pd.concat([
    did_dev[["mb_pre_z_x_post", "closure_share", "edu_spend_gdp"]],
    iso_dum_dev, year_dum_dev
], axis=1)
X_dev = sm.add_constant(X_dev, has_constant="add")
y_dev = did_dev["y_dev"]

did_dev_model = sm.OLS(y_dev, X_dev)
did_dev_res = did_dev_model.fit(cov_type="cluster", cov_kwds={"groups": did_dev["iso3"]})

print(did_dev_res.summary())

b_dev    = did_dev_res.params.get("mb_pre_z_x_post", np.nan)
se_dev   = did_dev_res.bse.get("mb_pre_z_x_post", np.nan)
pval_dev = did_dev_res.pvalues.get("mb_pre_z_x_post", np.nan)
print(f"INTERP (SENSITIVITY): +1 SD in pre-COVID mobile subs ⇒ {b_dev:.3f} change in enrollment deviation "
      f"(SE={se_dev:.3f}, p={pval_dev:.3f})")
