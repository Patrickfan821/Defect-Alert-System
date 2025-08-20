#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, io, base64, tempfile
from datetime import datetime
from typing import Optional

from flask import Flask, render_template, request, redirect, url_for, flash
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 必须放在前面
import matplotlib.pyplot as plt

# ---------- Config ----------
ALLOWED_EXT = {".csv", ".tsv", ".txt", ".xls", ".xlsx"}
UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "defect_dashboard_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "dev-secret"  # for flash messages

# ---------- Data helpers ----------
ALIASES = {
    "number": ["number", "work_order", "model", "board_number", "pcb_number", "pn"],
    "defect_text": ["defect_text", "defect", "failure_label", "failure_text", "ng_reason"],
    "defect_location": ["defect_location", "location", "station", "op", "process",
                        "analysis_route_step", "detection_route_step"],
    "time": ["analysis_date_time","detection_date_time","board_built_date","date","timestamp","time"],
    "material": ["material","mat","material_lot","material_batch"],
    "wo": ["number","wip_id","work_order","wo"]
}

def norm_cols(cols):
    return [str(c).strip().replace("/", "_").replace("-", "_").replace(" ", "_").lower() for c in cols]

def ensure_dt(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce")

def try_read(path: str, sheet: Optional[str]) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in [".csv",".tsv",".txt"]:
        try:
            df = pd.read_csv(path, sep="\t", engine="python")
            if df.shape[1] == 1:
                df = pd.read_csv(path)
        except Exception:
            df = pd.read_csv(path)
        df.columns = norm_cols(df.columns)
        return df
    else:
        raw = pd.read_excel(path, sheet_name=sheet or 0, header=None)
        hdr_idx = raw.dropna(how="all").index.min()
        hdr = raw.iloc[hdr_idx].tolist()
        df = raw.iloc[hdr_idx+1:].copy()
        df.columns = hdr
        df.columns = norm_cols(df.columns)
        return df

def resolve_col(df: pd.DataFrame, given: Optional[str], key: str) -> Optional[str]:
    if given and given in df.columns:
        return given
    if key in df.columns:
        return key
    for a in ALIASES.get(key, []):
        if a in df.columns:
            return a
    return None

def save_upload(file_storage) -> Optional[str]:
    if file_storage.filename == "":
        return None
    ext = os.path.splitext(file_storage.filename)[1].lower()
    if ext not in ALLOWED_EXT:
        raise ValueError(f"不支持的文件类型：{ext}")
    out_path = os.path.join(UPLOAD_DIR, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file_storage.filename}")
    file_storage.save(out_path)
    return out_path

# ---------- Plot helpers (return base64) ----------
def fig_to_base64(plt_fig):
    buf = io.BytesIO()
    plt_fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(plt_fig)
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("utf-8")

def draw_pareto_base64(counts: pd.Series, title: str) -> str:
    if counts is None or counts.empty:
        fig = plt.figure(figsize=(7,4))
        plt.title(title)
        plt.text(0.5,0.5,"No Data", ha="center", va="center")
        plt.axis('off')
        return fig_to_base64(fig)

    counts = counts.sort_values(ascending=False)
    cum = counts.cumsum()/counts.sum()*100
    x = np.arange(len(counts))

    fig = plt.figure(figsize=(7,4))
    ax1 = fig.add_subplot(111)
    ax1.bar(x, counts.values)
    ax1.set_ylabel("Count")
    ax1.set_title(title)
    ax1.grid(True, axis="y", linestyle=":")
    ax1.set_xticks(x)
    ax1.set_xticklabels(counts.index, rotation=45, ha="right")

    ax2 = ax1.twinx()
    ax2.plot(x, cum.values, marker="o")
    ax2.set_ylabel("Cum%")
    ax2.set_ylim(0, 110)
    ax2.axhline(80, color="gray", linestyle="--", linewidth=1)

    fig.tight_layout()
    return fig_to_base64(fig)

def draw_topstation_base64(series: pd.Series, title: str, topk=10) -> str:
    vc = series.value_counts().head(topk)
    fig = plt.figure(figsize=(7,4))
    plt.barh(range(len(vc)), vc.values)
    plt.yticks(range(len(vc)), vc.index)
    plt.gca().invert_yaxis()
    plt.xlabel("Count")
    plt.title(title)
    plt.grid(True, axis="x", linestyle=":")
    fig.tight_layout()
    return fig_to_base64(fig)

# ---------- Core analytics ----------
def build_dashboard_context(
    df: pd.DataFrame,
    model: str,
    col_number: str,
    col_defect: str,
    col_loc: str,
    col_time: Optional[str],
    col_material: Optional[str],
    batch_totals_path: Optional[str],
    change_log_path: Optional[str]
):
    df = df.copy()

    # 时间列
    if col_time:
        df[col_time] = ensure_dt(df[col_time])
    else:
        df["_row"] = np.arange(len(df))
        base = pd.Timestamp.today().normalize() - pd.Timedelta(days=len(df)//50 + 1)
        df["__ts"] = [base + pd.Timedelta(days=int(i//50)) for i in df["_row"]]
        col_time = "__ts"

    # 标准化
    df[col_number] = df[col_number].astype(str).str.strip()
    df[col_defect] = df[col_defect].astype(str).str.strip()
    df[col_loc] = df[col_loc].astype(str).str.strip()
    if col_material and col_material in df.columns:
        df[col_material] = df[col_material].astype(str).str.strip()

    # 过滤 Model
    df_model = df[df[col_number] == model].copy()
    if df_model.empty:
        raise ValueError(f"该数据中找不到 Model/Number = {model}")

    # 最近12批
    wo_col = resolve_col(df_model, None, "wo") or col_number
    df_model["_ts"] = df_model[col_time]
    batch_first = df_model.groupby(wo_col)["_ts"].min().sort_values()
    last12_wo = batch_first.index[-12:].tolist()
    df12 = df_model[df_model[wo_col].isin(last12_wo)].copy()

    last_prod_date = df_model["_ts"].max()

    # 柏拉图
    defect_counts = df12[col_defect].value_counts()
    pareto_b64 = draw_pareto_base64(defect_counts, f"{model} Top Issues (Last 12 Batches)")

    # Top1-3
    top3_defects = defect_counts.head(3).index.tolist()

    def top_k_text(values, k=3):
        if len(values)==0: return "-"
        vc = pd.Series(values).value_counts().head(k)
        return " | ".join([f"{i}({c})" for i,c in vc.items()])

    top_rows = []
    for i, d in enumerate(top3_defects, start=1):
        sub = df12[df12[col_defect]==d]
        mats = top_k_text(sub[col_material].dropna()) if (col_material and col_material in df12.columns) else "-"
        locs = top_k_text(sub[col_loc].dropna())
        top_rows.append({
            "rank": f"TOP{i}",
            "defect": d,
            "materials": mats,
            "stations": locs
        })

    # Yield
    yield_msg = "未提供批次总数，暂以“条数口径”展示（建议补齐分母以计算真实良率）"
    yield_value = None
    if batch_totals_path and os.path.exists(batch_totals_path):
        bt = pd.read_excel(batch_totals_path)
        bt.columns = norm_cols(bt.columns)
        if set(["work_order","total_units"]).issubset(set(bt.columns)):
            if "serial_number" in df12.columns:
                bad_units = df12.groupby(wo_col)["serial_number"].nunique().rename("bad_units")
            else:
                bad_units = df12.groupby(wo_col).size().rename("bad_units")
            tot = bt.groupby("work_order")["total_units"].max().rename("total_units")
            join = pd.concat([bad_units, tot], axis=1).dropna()
            if not join.empty and join["total_units"].gt(0).any():
                p = (join["bad_units"].sum()) / (join["total_units"].sum())
                yield_value = 1 - p
                yield_msg = f"{yield_value:.2%}（近12批）"
            else:
                yield_msg = "批次总数为空或为0，无法计算良率"
        else:
            yield_msg = "批次总数文件缺少列：work_order,total_units"

    # Top 不良工站图
    topstations_b64 = draw_topstation_base64(df12[col_loc], f"{model} Top Defect Stations (Last 12 Batches)")

    # 变更记录（可选）
    chg_rows = []
    if change_log_path and os.path.exists(change_log_path):
        chg_df = pd.read_excel(change_log_path)
        chg_df.columns = norm_cols(chg_df.columns)
        if "event_date" in chg_df.columns:
            chg_df["event_date"] = ensure_dt(chg_df["event_date"])
            cut = pd.Timestamp.today() - pd.DateOffset(years=1)
            chg_df = chg_df[chg_df["event_date"] >= cut]
        col_event = "event_date" if "event_date" in chg_df.columns else None
        col_type = "event_type" if "event_type" in chg_df.columns else None
        col_desc = "description" if "description" in chg_df.columns else None
        col_owner = "owner" if "owner" in chg_df.columns else ("responsible" if "responsible" in chg_df.columns else None)
        for i in range(min(len(chg_df), 8)):
            rr = chg_df.iloc[i]
            chg_rows.append({
                "date": str(rr.get(col_event, "") or ""),
                "type": str(rr.get(col_type, "") or ""),
                "desc": str(rr.get(col_desc, "") or ""),
                "owner": str(rr.get(col_owner, "") or "")
            })

    ctx = {
        "model": model,
        "last_prod_date": "-" if pd.isna(last_prod_date) else last_prod_date.strftime("%Y-%m-%d"),
        "pareto_b64": pareto_b64,
        "top_rows": top_rows,
        "yield_msg": yield_msg,
        "topstations_b64": topstations_b64,
        "changes": chg_rows
    }
    return ctx

# ---------- Routes ----------
@app.route("/", methods=["GET","POST"])
def index():
    if request.method == "POST":
        try:
            model = request.form.get("model", "").strip()
            sheet = request.form.get("sheet") or None
            col_number = request.form.get("col_number") or None
            col_defect = request.form.get("col_defect") or None
            col_loc    = request.form.get("col_loc") or None
            col_time   = request.form.get("col_time") or None
            col_material = request.form.get("col_material") or None

            f_data = request.files.get("data_file")
            f_totals = request.files.get("totals_file")
            f_chg = request.files.get("change_file")

            if not f_data or f_data.filename == "":
                flash("请上传数据文件（CSV/TSV/Excel）")
                return redirect(url_for("index"))
            if not model:
                flash("请填写 Model 名称")
                return redirect(url_for("index"))

            data_path = save_upload(f_data)
            totals_path = save_upload(f_totals) if f_totals and f_totals.filename else None
            change_path = save_upload(f_chg) if f_chg and f_chg.filename else None

            df = try_read(data_path, sheet)

            # 自动解析列名（若未手动指定）
            col_number = resolve_col(df, col_number, "number")
            col_defect = resolve_col(df, col_defect, "defect_text")
            col_loc    = resolve_col(df, col_loc,    "defect_location")
            col_time   = resolve_col(df, col_time,   "time")
            col_material = resolve_col(df, col_material, "material")

            missing = [k for k,v in [("number",col_number),("defect_text",col_defect),("defect_location",col_loc)] if v is None]
            if missing:
                flash(f"未找到必要字段: {missing}。请返回并在高级选项里指定列名。当前列示例：{list(df.columns)[:12]} ...")
                return redirect(url_for("index"))

            ctx = build_dashboard_context(
                df=df, model=model,
                col_number=col_number, col_defect=col_defect, col_loc=col_loc,
                col_time=col_time, col_material=col_material,
                batch_totals_path=totals_path, change_log_path=change_path
            )
            return render_template("results.html", **ctx)
        except Exception as e:
            flash(f"处理失败：{e}")
            return redirect(url_for("index"))

    return render_template("index.html")

if __name__ == "__main__":
    # 在本机调试用： http://127.0.0.1:5000
    app.run(host="127.0.0.1", port=5000, debug=True)