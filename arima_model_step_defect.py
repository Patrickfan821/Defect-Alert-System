# -*- coding: utf-8 -*-
"""
ARIMA for (Model + Step + Defect Text) on Count & Frequency
- Reads TSV (data.csv with tab separator)
- Uses Number as Model
- Builds daily/monthly series, fits ARIMA, plots & saves forecasts
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.arima.model import ARIMA
from pathlib import Path

# ============== User Params ==============
CSV_PATH = "data.csv"               # Your data file (TSV / tab-separated)
MODEL_NAME = "DZ-25499CRV8-SMT"          # We treat Number as Model
DEFECT_TEXT = "Operator error"      # Defect Text to analyze
STEP_NAME   = "DIAG / FVT_Debug"    # Analysis Route Step to analyze
AGG = "D"                           # 'D' (daily) or 'M' (monthly)
MONTHS_BACK = 12                  # e.g., 12 to show only last 12 months; None = no cut
FORECAST_STEPS = 3 if AGG.upper() == "M" else 14
DENOM = "model_step"                # 'model_step' or 'model'
DIAG = True                         # Print available values to help pick filters

# Optional: prevent minus sign issue; keep labels in English to avoid font issues
plt.rcParams["axes.unicode_minus"] = False

# ============== Helpers ==============
def _norm_series(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower()

def _unify_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Unify column names; build 'Model' from 'Number'; clean datetime/text columns."""
    # 1) Strip header spaces
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # 2) Normalize headers (compat)
    rename_map = {
        "Model Name": "Model",
        "Material": "Material",
        "Defect Location": "Defect Location",
        "Defect Text": "Defect Text",
        "Number": "Number",
        "Analysis Route Step": "Analysis Route Step",
        "Detection Date Time": "Detection Date Time",
    }
    for old, new in rename_map.items():
        if old in df.columns:
            df.rename(columns={old: new}, inplace=True)

    # 3) Build Model from Number (your rule)
    if "Number" in df.columns:
        df["Model"] = df["Number"].astype(str).str.strip()
    elif "Model" in df.columns:
        df["Model"] = df["Model"].astype(str).str.strip()
    elif "Material" in df.columns:
        df["Model"] = df["Material"].astype(str).str.strip()
    else:
        raise ValueError("No Number/Model Name/Material to define 'Model'.")

    # 4) Parse datetime robustly
    if "Detection Date Time" not in df.columns:
        raise ValueError("Missing column: 'Detection Date Time'")
    try:
        # pandas 2.0+ supports format='mixed'
        df["Detection Date Time"] = pd.to_datetime(
            df["Detection Date Time"], format="mixed", errors="coerce"
        )
    except TypeError:
        df["Detection Date Time"] = pd.to_datetime(
            df["Detection Date Time"], errors="coerce"
        )
    df = df.dropna(subset=["Detection Date Time"])

    # 5) Clean text cols
    for c in ("Defect Text", "Analysis Route Step"):
        if c not in df.columns:
            raise ValueError(f"Missing column: '{c}'")
        df.loc[:, c] = df[c].astype(str).str.strip()  # ✅ 用 .loc 赋值
    keep = ["Model", "Defect Text", "Number", "Analysis Route Step", "Detection Date Time"]
    keep = [c for c in keep if c in df.columns]
    df = df.loc[:, keep].dropna().copy()  # ✅ 选列后再 copy 一次
    return df

    # 6) Keep key columns
    keep = ["Model", "Defect Text", "Number", "Analysis Route Step", "Detection Date Time"]
    keep = [c for c in keep if c in df.columns]
    return df[keep].dropna()

def print_diagnostics(df: pd.DataFrame, months_back):
    """Print top available values and windowed row counts to help pick filters."""
    print("\n=== Available values (first 30) ===")
    print("Models (Number→Model):")
    print(df["Model"].dropna().astype(str).str.strip().unique()[:30])
    print("\nDefect Text:")
    print(df["Defect Text"].dropna().astype(str).str.strip().unique()[:30])
    print("\nAnalysis Route Step:")
    print(df["Analysis Route Step"].dropna().astype(str).str.strip().unique()[:30])

    df2 = df.copy()
    df2["Detection Date Time"] = pd.to_datetime(df2["Detection Date Time"], errors="coerce")
    df2 = df2.dropna(subset=["Detection Date Time"])
    if months_back:
        cut = df2["Detection Date Time"].max() - pd.DateOffset(months=int(months_back))
        df2 = df2[df2["Detection Date Time"] >= cut]
    print(f"\nRows after date parse: {len(df)}; after last {months_back} months cut: {len(df2)}")

def build_daily_or_monthly_series(
    df: pd.DataFrame, model: str, defect_text: str, step: str,
    agg="M", denom="model_step", months_back=None
) -> pd.DataFrame:
    """Return a time series DataFrame with columns ['Count','Freq'] indexed by date or month."""
    d = df.copy()
    d["Date"] = d["Detection Date Time"].dt.floor("D")

    # Case-insensitive, whitespace-insensitive filters
    m_mask = _norm_series(d["Model"]) == model.strip().lower()
    s_mask = _norm_series(d["Analysis Route Step"]) == step.strip().lower()
    d_step  = d.loc[m_mask & s_mask].copy()
    d_model = d.loc[m_mask].copy()
    d_mask  = _norm_series(d_step["Defect Text"]) == defect_text.strip().lower()
    num = d_step.loc[d_mask].groupby("Date").size().rename("Count_num")

    if denom == "model_step":
        den = d_step.groupby("Date").size().rename("Count_den")
    else:
        den = d_model.groupby("Date").size().rename("Count_den")

    ts = pd.concat([num, den], axis=1).fillna(0.0)
    ts["Freq"] = np.where(ts["Count_den"] > 0, ts["Count_num"] / ts["Count_den"], 0.0)

    # Resample
    if agg.upper() == "M":
        ts_m = pd.DataFrame({
            "Count": ts["Count_num"].resample("MS").sum(),
            "Denom": ts["Count_den"].resample("MS").sum()
        })
        ts_m["Freq"] = np.where(ts_m["Denom"] > 0, ts_m["Count"] / ts_m["Denom"], 0.0)
        ts = ts_m[["Count", "Freq"]]
    else:
        ts = ts[["Count_num", "Freq"]].rename(columns={"Count_num": "Count"})

    if (months_back is not None) and (len(ts) > 0):
        start_cut = ts.index.max() - pd.DateOffset(months=int(months_back))
        ts = ts[ts.index >= start_cut]

    # Make sure numeric
    ts["Count"] = ts["Count"].astype(float)
    ts["Freq"] = ts["Freq"].astype(float)
    return ts

def fit_arima_and_forecast(series, steps=6):
    import pandas as pd
    from statsmodels.tsa.arima.model import ARIMA

    y = series.dropna().astype(float)
    n = len(y)
    if n == 0:
        raise ValueError("Empty series.")
    # 极短序列：直接朴素预测
    if n < 3:
        fc_idx = pd.date_range(start=series.index[-1], periods=steps+1, freq=series.index.freq or "D")[1:]
        fc = pd.Series([y.iloc[-1]]*steps, index=fc_idx)
        return None, fc

    # 根据样本量设置候选阶数（由复杂到简单）
    if n >= 24:
        candidates = [((2,1,2), None), ((1,1,1), None), ((1,1,0), None), ((0,1,1), None), ((0,1,0), "c")]
    elif n >= 10:
        candidates = [((1,1,1), None), ((1,1,0), None), ((0,1,1), None), ((0,1,0), "c")]
    else:
        candidates = [((0,1,0), "c"), ((1,0,0), None), ((0,0,1), None)]

    last_err = None
    for (order, trend) in candidates:
        try:
            model = ARIMA(y, order=order, trend=trend) if trend else ARIMA(y, order=order)
            res = model.fit()
            fc = res.forecast(steps=steps)
            return res, fc
        except Exception as e:
            last_err = e

    # 仍失败：朴素持平兜底
    fc_idx = pd.date_range(start=series.index[-1], periods=steps+1, freq=series.index.freq or "D")[1:]
    fc = pd.Series([y.iloc[-1]]*steps, index=fc_idx)
    return None, fc

def plot_with_forecast(idx_formatter, hist_series, fc_series, title, ylabel):
    plt.figure(figsize=(10, 5))
    hist_series.plot(label="Historical")
    fc_series.plot(label="Forecast", linestyle="--", marker="o")
    ax = plt.gca()
    ax.xaxis.set_major_formatter(idx_formatter)
    if isinstance(idx_formatter, mdates.DateFormatter):
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        plt.xticks(rotation=45)
    plt.title(title)
    plt.xlabel("Month" if isinstance(idx_formatter, mdates.DateFormatter) else "Time")
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ============== Main ==============
if __name__ == "__main__":
    # 1) Read TSV (tab-separated)
    p = Path(CSV_PATH)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p.resolve()}")
    raw = pd.read_csv(p, sep="\t")

    # 2) Unify columns & clean
    df = _unify_columns(raw)

    # 3) Diagnostics (optional)
    if DIAG:
        print_diagnostics(df, MONTHS_BACK)

    # 4) Build series
    ts = build_daily_or_monthly_series(
    df, MODEL_NAME, DEFECT_TEXT, STEP_NAME,
    agg=AGG, denom=DENOM, months_back=MONTHS_BACK
)

if ts.empty:
    print("\n[Auto] No exact match for the given triple. Trying the most frequent triple in data...")
    top_idx = (
        df.groupby(["Model", "Analysis Route Step", "Defect Text"])
          .size()
          .sort_values(ascending=False)
          .index
    )
    used = False
    for m, s, d in top_idx:
        ts_try = build_daily_or_monthly_series(
            df, m, d, s,  # 注意顺序：model, defect_text, step
            agg=AGG, denom=DENOM, months_back=MONTHS_BACK
        )
        if not ts_try.empty:
            MODEL_NAME, STEP_NAME, DEFECT_TEXT = m, s, d
            ts = ts_try
            print(f"[Auto] Using MODEL='{MODEL_NAME}', STEP='{STEP_NAME}', DEFECT='{DEFECT_TEXT}'")
            used = True
            break
    if not used:
        raise SystemExit("Still no valid triple found. Check DIAG lists & data time window.")

    # 5) Fit & forecast
    print(f"\n[Info] Fitting ARIMA for COUNT: {MODEL_NAME} | {STEP_NAME} | {DEFECT_TEXT}")
    res_cnt, fc_cnt = fit_arima_and_forecast(ts["Count"],  steps=FORECAST_STEPS)

    print(f"[Info] Fitting ARIMA for FREQ:  {MODEL_NAME} | {STEP_NAME} | {DEFECT_TEXT}")
    res_frq, fc_frq = fit_arima_and_forecast(ts["Freq"], steps=FORECAST_STEPS)

    # 6) Plot
    idx_fmt = mdates.DateFormatter("%Y-%m") if AGG.upper() == "M" else mdates.AutoDateFormatter(mdates.AutoDateLocator())
    plot_with_forecast(
        idx_fmt, ts["Count"], fc_cnt,
        title=f"Count Forecast - {MODEL_NAME} | {STEP_NAME} | {DEFECT_TEXT}",
        ylabel="Defect Count"
    )
    plot_with_forecast(
        idx_fmt, ts["Freq"], fc_frq,
        title=f"Frequency Forecast - {MODEL_NAME} | {STEP_NAME} | {DEFECT_TEXT}",
        ylabel="Defect Frequency"
    )

    # 7) Save forecasts
    out_base = f"{MODEL_NAME}_{STEP_NAME}_{DEFECT_TEXT}".replace(" ", "_").replace("/", "-")
    pd.DataFrame({"Date": fc_cnt.index, "Forecast_Count": fc_cnt.values}).to_csv(f"fc_count_{out_base}.csv", index=False)
    pd.DataFrame({"Date": fc_frq.index, "Forecast_Freq":  fc_frq.values}).to_csv(f"fc_freq_{out_base}.csv",  index=False)
    print("\nSaved:", f"fc_count_{out_base}.csv", "and", f"fc_freq_{out_base}.csv")