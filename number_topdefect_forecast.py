#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
number_topdefect_forecast.py
--------------------------------------------------
Compute historical Top3 defects per "Number" (PCB model), find the top defect location
for each of those Top3 defects, and forecast future defect counts per (Number, Defect).

Features
- Auto-detect input type: CSV/TSV/Excel; auto-detect header row for Excel
- Auto-normalize column names; flexible alias mapping
- Historical summary:
  * Top3 defects per Number by frequency
  * For each (Number, Defect), top defect_location by frequency
- Forecast:
  * Daily aggregation per (Number, Defect)
  * 14-day forecast via ARIMA (AIC model selection among a few orders)
  * Fallback to "last-7-day mean" if data too short or ARIMA not available

Outputs
- Excel file with 2 sheets: Top3_by_Number, Forecast_Top3
- Optional CSV outputs via CLI switches

Usage (examples)
----------------
# Minimal (auto detect file type and separator)
python number_topdefect_forecast.py --input data.csv --output out.xlsx

# Explicit sheets + output CSVs
python number_topdefect_forecast.py --input defects.xlsx --sheet DefectRawData \
  --top3_csv top3.csv --forecast_csv forecast.csv

# Force column names if auto-detection fails
python number_topdefect_forecast.py --input data.csv \
  --col-number number --col-defect defect_text --col-location defect_location --col-time analysis_date_time

Requirements
- pandas, numpy, matplotlib (optional for future charts)
- statsmodels (recommended for ARIMA). If missing, fallback uses moving average.

Author: You
"""
from __future__ import annotations

import os
import argparse
from typing import List, Optional, Tuple, Dict
import pandas as pd
import numpy as np

# Optional (ARIMA); if not present, code falls back to moving average
try:
    from statsmodels.tsa.arima.model import ARIMA
except Exception:
    ARIMA = None

# --------------- Utilities ---------------
ALIASES = {
    "number": ["number", "work_order", "model", "board_number", "pcb_number", "pn"],
    "defect_text": ["defect_text", "defect", "failure_label", "failure_text", "ng_reason"],
    "defect_location": ["defect_location", "location", "station", "op", "process", "analysis_route_step", "detection_route_step"],
    "time": ["analysis_date_time", "detection_date_time", "board_built_date", "date", "timestamp", "time"]
}

def norm_cols(cols: List[str]) -> List[str]:
    """Normalize column names: lowercase, strip, replace separators."""
    out = []
    for c in cols:
        s = str(c).strip().replace("/", "_").replace("-", "_").replace(" ", "_").lower()
        out.append(s)
    return out

def ensure_datetime(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")

def try_read_input(path: str, sheet: Optional[str]) -> pd.DataFrame:
    """
    Read CSV/TSV/Excel with robust header handling.
    - CSV/TSV: auto-sep detection (tab or comma); falls back to comma.
    - Excel: detect first non-empty row as header if needed.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext in [".csv", ".tsv", ".txt"]:
        # try tab first (common for MES exports), then comma
        try:
            df = pd.read_csv(path, sep="\t", engine="python")
            if df.shape[1] == 1:  # probably comma-separated
                df = pd.read_csv(path)
        except Exception:
            df = pd.read_csv(path)
        df.columns = norm_cols(df.columns)
        return df
    else:
        # Excel
        raw = pd.read_excel(path, sheet_name=sheet or 0, header=None)
        # find first non-empty row as header
        hdr_idx = raw.dropna(how="all").index.min()
        hdr = raw.iloc[hdr_idx].tolist()
        df = raw.iloc[hdr_idx+1:].copy()
        df.columns = hdr
        df.columns = norm_cols(df.columns)
        return df

def resolve_column(df: pd.DataFrame, col_name: Optional[str], key: str) -> Optional[str]:
    """
    Resolve a column for a logical key ("number", "defect_text", "defect_location", "time").
    Priority: explicit --col-xxx > df columns > ALIASES mapping.
    """
    if col_name and col_name in df.columns:
        return col_name
    # exact match
    if key in df.columns:
        return key
    # alias match
    for a in ALIASES.get(key, []):
        if a in df.columns:
            return a
    return None

# --------------- Core Logic ---------------
def compute_top3_with_top_location(df: pd.DataFrame, col_number: str, col_defect: str, col_loc: str) -> pd.DataFrame:
    """
    Return tidy table with columns:
    [number, rank_within_number, defect_text, count, defect_location, loc_count]
    """
    # 统计 (Number, Defect) 次数
    cnt = (
        df.groupby([col_number, col_defect], dropna=False)
          .size().reset_index(name="count")
    )

    # 先按 Number 升序、count 降序排序，再用 cumcount 生成稳定的整数名次（从 1 开始）
    cnt = cnt.sort_values([col_number, "count"], ascending=[True, False])
    cnt["rank_within_number"] = cnt.groupby(col_number).cumcount() + 1

    # 仅保留 Top3
    top3 = cnt[cnt["rank_within_number"] <= 3].copy()

    # 统计 (Number, Defect, Location) 次数，并取每个 (Number, Defect) 的 Top1 站位
    loc_cnt = (
        df.groupby([col_number, col_defect, col_loc], dropna=False)
          .size().reset_index(name="loc_count")
    )
    loc_top = (
        loc_cnt.sort_values([col_number, col_defect, "loc_count"], ascending=[True, True, False])
               .drop_duplicates([col_number, col_defect])
    )

    # 合并并整理列名
    out = top3.merge(loc_top, on=[col_number, col_defect], how="left")
    out = out.rename(columns={
        col_number: "number",
        col_defect: "defect_text",
        col_loc: "defect_location"
    })
    out = out[["number", "rank_within_number", "defect_text", "count", "defect_location", "loc_count"]]
    out = out.sort_values(["number", "rank_within_number", "count"], ascending=[True, True, False])
    return out

def aggregate_daily(df: pd.DataFrame, col_number: str, col_defect: str, col_time: str) -> pd.DataFrame:
    work = df[[col_number, col_defect, col_time]].copy()
    work.columns = ["number","defect_text","ts"]
    work["ts"] = ensure_datetime(work["ts"])
    work["_date"] = work["ts"].dt.floor("D")
    daily = work.groupby(["number","defect_text","_date"]).size().reset_index(name="count")
    return daily

def arima_or_mean_forecast(series: pd.Series, horizon: int = 14) -> Tuple[pd.Series, str]:
    """
    ARIMA forecast with small candidate set; fallback to mean(last7).
    """
    s = series.asfreq("D").fillna(0)
    if (ARIMA is None) or (len(s.dropna()) < 7):
        avg = s[-7:].mean() if len(s) else 0.0
        idx = pd.date_range(start=s.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D")
        return pd.Series([avg]*horizon, index=idx, name="forecast"), "mean(last7)"

    best = None
    for order in [(1,0,0),(0,1,1),(1,1,1),(2,1,2)]:
        try:
            fit = ARIMA(s, order=order, enforce_stationarity=False, enforce_invertibility=False).fit()
            aic = fit.aic
            if (best is None) or (aic < best[0]):
                best = (aic, order, fit)
        except Exception:
            continue

    if best is None:
        avg = s[-7:].mean()
        idx = pd.date_range(start=s.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D")
        return pd.Series([avg]*horizon, index=idx, name="forecast"), "mean(last7)"

    fit = best[2]
    try:
        fc = fit.forecast(steps=horizon)
        fc.name = "forecast"
        return fc, f"ARIMA{best[1]}"
    except Exception:
        avg = s[-7:].mean()
        idx = pd.date_range(start=s.index.max() + pd.Timedelta(days=1), periods=horizon, freq="D")
        return pd.Series([avg]*horizon, index=idx, name="forecast"), "mean(last7)"

def forecast_top3(daily: pd.DataFrame, top3: pd.DataFrame, max_numbers: int = 50) -> pd.DataFrame:
    rows = []
    for num in top3["number"].dropna().unique().tolist()[:max_numbers]:
        sub_top = top3[top3["number"] == num].sort_values("rank_within_number").head(3)
        for _, r in sub_top.iterrows():
            dfx = daily[(daily["number"] == num) & (daily["defect_text"] == r["defect_text"])]
            if dfx.empty:
                continue
            s = dfx.set_index("_date")["count"].sort_index()
            fc, model = arima_or_mean_forecast(s, horizon=14)
            for d, v in fc.items():
                rows.append({
                    "number": num,
                    "defect_text": r["defect_text"],
                    "horizon_date": d,
                    "forecast_count": float(v),
                    "model": model
                })
    return pd.DataFrame(rows).sort_values(["number","defect_text","horizon_date"])

# --------------- CLI ---------------
def main():
    parser = argparse.ArgumentParser(description="Top3 defects per Number + 14-day forecasts")
    parser.add_argument("--input", required=True, help="Path to input file (CSV/TSV/Excel)")
    parser.add_argument("--sheet", default=None, help="Excel sheet name (if Excel)")
    parser.add_argument("--output", required=True, help="Path to output Excel")
    parser.add_argument("--top3_csv", default=None, help="Optional path to write Top3 CSV")
    parser.add_argument("--forecast_csv", default=None, help="Optional path to write Forecast CSV")

    # manual column overrides
    parser.add_argument("--col-number", dest="col_number", default=None, help="Column for Number")
    parser.add_argument("--col-defect", dest="col_defect", default=None, help="Column for defect_text")
    parser.add_argument("--col-location", dest="col_location", default=None, help="Column for defect_location")
    parser.add_argument("--col-time", dest="col_time", default=None, help="Column for timestamp")

    args = parser.parse_args()

    # Read
    df = try_read_input(args.input, args.sheet)

    # Resolve columns
    col_number = resolve_column(df, args.col_number, "number")
    col_defect = resolve_column(df, args.col_defect, "defect_text")
    col_loc    = resolve_column(df, args.col_location, "defect_location")
    col_time   = resolve_column(df, args.col_time, "time")

    missing = [k for k,v in [("number",col_number),("defect_text",col_defect),("defect_location",col_loc)] if v is None]
    if missing:
        raise SystemExit(f"❌ 未找到必要字段：{missing}\n"
                         f"请使用 --col-number/--col-defect/--col-location 指定，或修改表头。"
                         f"\n当前列: {list(df.columns)[:15]} ...")

    # Historical summary
    top3 = compute_top3_with_top_location(df, col_number, col_defect, col_loc)

    # Forecast input: need time column; fabricate a coarse time series if missing
    if col_time is None:
        df = df.copy()
        df["_row_idx"] = np.arange(len(df))
        base = pd.Timestamp.today().normalize() - pd.Timedelta(days=len(df))
        df["__ts"] = [base + pd.Timedelta(days=int(i//100)) for i in df["_row_idx"]]
        col_time = "__ts"
    daily = aggregate_daily(df, col_number, col_defect, col_time)

    forecast = forecast_top3(daily, top3, max_numbers=200)

    # Write output
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with pd.ExcelWriter(args.output, engine="xlsxwriter", datetime_format="yyyy-mm-dd") as writer:
        top3.to_excel(writer, index=False, sheet_name="Top3_by_Number")
        forecast.to_excel(writer, index=False, sheet_name="Forecast_Top3")
        readme = pd.DataFrame({
            "字段": ["number","defect_text","defect_location","rank_within_number","count","loc_count","horizon_date","forecast_count","model"],
            "含义": [
                "PCB型号/工单号","坏相类型","缺陷位置/站位","在该型号内的排名（按坏相出现次数）","该型号下该坏相出现次数",
                "该型号+坏相组合中出现最多的站位次数","预测日期","预测的每日坏相条数（按型号+坏相）","使用的模型（ARIMA或均值）"
            ]
        })
        readme.to_excel(writer, index=False, sheet_name="README")

    if args.top3_csv:
        top3.to_csv(args.top3_csv, index=False, encoding="utf-8-sig")
    if args.forecast_csv:
        forecast.to_csv(args.forecast_csv, index=False, encoding="utf-8-sig")

    print(f"✅ Done. Excel saved to: {args.output}")
    print(f"   Rows: Top3={len(top3)}, Forecast={len(forecast)}")
    if col_time == "__ts":
        print("⚠️ 未找到有效时间列，已按照行号粗略构造日期（每100行合并为一天）。建议提供时间戳以获得更准确预测。")

if __name__ == "__main__":
    main()
