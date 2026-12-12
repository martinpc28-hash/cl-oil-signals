"""Análisis del petróleo con datos gratuitos: inventarios EIA, OVX (Cboe), WTI y tipos del Tesoro.

Uso: python analyze.py [carpeta_raw]   (por defecto la descarga más reciente)
Genera data/analysis.json para el dashboard y un resumen por consola.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
raw_dirs = sorted((BASE / "data" / "raw").iterdir())
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else raw_dirs[-1]

# ---------- Carga ----------
wti = pd.read_csv(RAW / "wti.csv")
wti.columns = ["date", "wti"]
wti["date"] = pd.to_datetime(wti["date"])
wti["wti"] = pd.to_numeric(wti["wti"], errors="coerce")
wti = wti.dropna().set_index("date")["wti"]
wti = wti[wti > 0]  # abril 2020 (precio negativo) rompe los log-retornos

# Relleno con el futuro de mes cercano (CL=F) para los días que la EIA aún no ha publicado
eia_last = wti.index[-1]
fill_days, basis = [], None
if (RAW / "cl_front.csv").exists():
    cl = pd.read_csv(RAW / "cl_front.csv", parse_dates=["date"]).set_index("date")["cl"].dropna()
    overlap = pd.concat([wti, cl], axis=1, join="inner").tail(20)
    basis = float((overlap.iloc[:, 0] - overlap.iloc[:, 1]).mean()) if len(overlap) else None
    extra = cl[cl.index > eia_last] + (basis or 0.0)  # ajuste spot-futuro para evitar saltos
    if len(extra):
        wti = pd.concat([wti, extra]).sort_index()
        fill_days = [d.strftime("%Y-%m-%d") for d in extra.index]

ovx = pd.read_csv(RAW / "ovx.csv")
ovx.columns = [c.strip().lower() for c in ovx.columns]
ovx["date"] = pd.to_datetime(ovx["date"], format="%m/%d/%Y")
ovx = ovx.set_index("date")["ovx" if "ovx" in ovx.columns else "close"].rename("ovx")

stocks = pd.read_excel(RAW / "crude_stocks.xls", sheet_name="Data 1", skiprows=2)
stocks.columns = ["date", "stocks"]
stocks["date"] = pd.to_datetime(stocks["date"])
stocks = stocks.set_index("date")["stocks"] / 1000  # millones de barriles

tsy = pd.read_csv(RAW / "treasury.csv")
tsy["Date"] = pd.to_datetime(tsy["Date"])
tsy = tsy.set_index("Date").sort_index()
rates = pd.DataFrame({"y10": tsy["10 Yr"], "y2": tsy["2 Yr"]})
rates["slope"] = rates["y10"] - rates["y2"]

# ---------- 1) Inventarios vs media estacional de 5 años ----------
s = stocks.to_frame()
s["week"] = s.index.isocalendar().week.clip(upper=52).astype(int)
s["year"] = s.index.year
s["chg"] = s["stocks"].diff()


def seasonal(row_year, week, col):
    m = s[(s["year"] >= row_year - 5) & (s["year"] < row_year) & (s["week"] == week)]
    return m[col].mean()


s["avg5_level"] = [seasonal(y, w, "stocks") for y, w in zip(s["year"], s["week"])]
s["avg5_chg"] = [seasonal(y, w, "chg") for y, w in zip(s["year"], s["week"])]
s["dev_pct"] = (s["stocks"] / s["avg5_level"] - 1) * 100
s["surprise"] = s["chg"] - s["avg5_chg"]  # +: acumulación mayor de lo normal (bajista)

# Retorno del WTI la semana siguiente al dato (dato de inventario fecha viernes; publicación miércoles siguiente)
wti_w = wti.resample("W-FRI").last()
fwd1 = np.log(wti_w.shift(-2) / wti_w.shift(-1))  # de la semana de publicación a la siguiente
fwd4 = np.log(wti_w.shift(-5) / wti_w.shift(-1))
w = s.join(pd.DataFrame({"fwd1": fwd1, "fwd4": fwd4}), how="inner").dropna(subset=["surprise", "fwd1"])
w = w[w.index >= "2000-01-01"]

w["surprise_q"] = pd.qcut(w["surprise"], 5, labels=["Gran salida", "Salida", "Normal", "Entrada", "Gran entrada"])
surprise_tbl = w.groupby("surprise_q", observed=True)["fwd4"].agg(["mean", "count"])
w["dev_q"] = pd.qcut(w["dev_pct"], 5, labels=["Muy bajos", "Bajos", "Normales", "Altos", "Muy altos"])
dev_tbl = w.groupby("dev_q", observed=True)["fwd4"].agg(["mean", "count"])
corr_dev_fwd4 = w["dev_pct"].corr(w["fwd4"])
corr_sur_fwd1 = w["surprise"].corr(w["fwd1"])

# ---------- 2) OVX vs volatilidad realizada (prima de volatilidad) ----------
ret = np.log(wti).diff()
rv_fwd21 = ret.rolling(21).std().shift(-21) * np.sqrt(252) * 100  # volatilidad realizada próximos 21 días
rv_past21 = ret.rolling(21).std() * np.sqrt(252) * 100
v = pd.DataFrame({"ovx": ovx, "rv_fwd": rv_fwd21, "rv_past": rv_past21}).dropna()
v["vrp"] = v["ovx"] - v["rv_fwd"]
ovx_pct = ovx.rank(pct=True)
v["ovx_q"] = pd.qcut(v["ovx"], 5, labels=["Q1 bajo", "Q2", "Q3", "Q4", "Q5 alto"])
fwd21_ret = np.log(wti.shift(-21) / wti) * 100
v = v.join(fwd21_ret.rename("ret_fwd21"), how="left")
ovx_tbl = v.groupby("ovx_q", observed=True).agg(
    ovx=("ovx", "mean"), rv_fwd=("rv_fwd", "mean"), ret_fwd21=("ret_fwd21", "mean"),
    hit=("ret_fwd21", lambda x: (x > 0).mean() * 100), n=("ovx", "count"))

# ---------- 3) Petróleo y tipos ----------
m = pd.DataFrame({"wti": wti, "y10": rates["y10"], "slope": rates["slope"]}).dropna()
mw = m.resample("W-FRI").last().pct_change().dropna()
mw2 = m.resample("W-FRI").last().diff().dropna()
roll_corr = np.log(m["wti"]).resample("W-FRI").last().diff().rolling(52).corr(
    m["y10"].resample("W-FRI").last().diff()).dropna()

# ---------- Estado actual ----------
last = s.dropna(subset=["avg5_level"]).iloc[-1]
latest = {
    "stocks_date": s.index[-1].strftime("%Y-%m-%d"),
    "stocks": round(float(s["stocks"].iloc[-1]), 1),
    "chg": round(float(s["chg"].iloc[-1]), 2),
    "avg5_chg": round(float(last["avg5_chg"]), 2),
    "surprise": round(float(last["surprise"]), 2),
    "dev_pct": round(float(last["dev_pct"]), 2),
    "wti_date": wti.index[-1].strftime("%Y-%m-%d"),
    "wti": round(float(wti.iloc[-1]), 2),
    "wti_eia_last": eia_last.strftime("%Y-%m-%d"),
    "wti_fill_days": fill_days,
    "wti_basis_20d": round(basis, 2) if basis is not None else None,
    "wti_chg_1m": round(float((wti.iloc[-1] / wti.iloc[-22] - 1) * 100), 2),
    "ovx_date": ovx.index[-1].strftime("%Y-%m-%d"),
    "ovx": round(float(ovx.iloc[-1]), 2),
    "ovx_pct": round(float(ovx_pct.iloc[-1] * 100), 1),
    "rv21": round(float(rv_past21.iloc[-1]), 2),
    "y10": float(rates["y10"].iloc[-1]),
    "slope": round(float(rates["slope"].iloc[-1]), 2),
    "corr_oil_y10_52w": round(float(roll_corr.iloc[-1]), 2),
}


def series(sr, start="2015-01-01", fmt="%Y-%m-%d", digits=2):
    sr = sr[sr.index >= start].dropna()
    return {"x": [d.strftime(fmt) for d in sr.index], "y": [round(float(x), digits) for x in sr.values]}


wti_w_s = wti.resample("W-FRI").last()
ovx_w = ovx.resample("W-FRI").last()
rv_w = rv_past21.resample("W-FRI").last()
seas = s[s.index >= "2015-01-01"]

out = {
    "source_dir": RAW.name,
    "latest": latest,
    "charts": {
        "wti": series(wti_w_s),
        "ovx": series(ovx_w),
        "rv": series(rv_w),
        "stocks": series(seas["stocks"]),
        "avg5": series(seas["avg5_level"]),
        "dev_pct": series(seas["dev_pct"]),
        "roll_corr": series(roll_corr),
        "y10": series(rates["y10"].resample("W-FRI").last()),
    },
    "tables": {
        "surprise": [{"q": str(k), "fwd4": round(r["mean"] * 100, 2), "n": int(r["count"])} for k, r in surprise_tbl.iterrows()],
        "dev": [{"q": str(k), "fwd4": round(r["mean"] * 100, 2), "n": int(r["count"])} for k, r in dev_tbl.iterrows()],
        "ovx": [{"q": str(k), "ovx": round(r["ovx"], 1), "rv_fwd": round(r["rv_fwd"], 1),
                 "ret_fwd21": round(r["ret_fwd21"], 2), "hit": round(r["hit"], 1), "n": int(r["n"])} for k, r in ovx_tbl.iterrows()],
    },
    "stats": {
        "corr_dev_fwd4": round(float(corr_dev_fwd4), 3),
        "corr_surprise_fwd1": round(float(corr_sur_fwd1), 3),
        "vrp_mean": round(float(v["vrp"].mean()), 2),
        "vrp_pos_pct": round(float((v["vrp"] > 0).mean() * 100), 1),
        "corr_ovx_rvfwd": round(float(v["ovx"].corr(v["rv_fwd"])), 3),
        "corr_rvpast_rvfwd": round(float(v["rv_past"].corr(v["rv_fwd"])), 3),
        "n_weeks": int(len(w)),
        "ovx_start": ovx.index[0].strftime("%Y-%m-%d"),
    },
}
# ---------- Señales de compra/venta ----------
import signals as sigmod  # noqa: E402

sg = sigmod.run(wti, ovx, s["dev_pct"].dropna())
eq = sg["equity"].resample("W-FRI").last()
out["signals"] = {
    "current": sg["current"], "stats": sg["stats"], "by_state": sg["by_state"],
    "trades": sg["trades"], "start": sg["start"],
    "equity": {"x": [d.strftime("%Y-%m-%d") for d in eq.index],
               "strat": [round(float(v), 4) for v in eq["strat"]], "bh": [round(float(v), 4) for v in eq["bh"]]},
    "signal_w": series(sg["signal_series"].resample("W-FRI").last(), digits=0),
}

(BASE / "data" / "analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

print("== Estado actual ==")
for k, val in latest.items():
    print(f"  {k}: {val}")
print("\n== Sorpresa de inventarios -> retorno WTI 4 semanas (%) ==")
print((surprise_tbl.assign(mean=surprise_tbl["mean"] * 100)).round(2))
print(f"  corr(sorpresa, ret 1s) = {corr_sur_fwd1:.3f}")
print("\n== Desviación vs media 5 años -> retorno WTI 4 semanas (%) ==")
print((dev_tbl.assign(mean=dev_tbl["mean"] * 100)).round(2))
print(f"  corr(desviación, ret 4s) = {corr_dev_fwd4:.3f}")
print("\n== Quintiles de OVX ==")
print(ovx_tbl.round(2))
print(f"\n  Prima de volatilidad media (OVX - RV futura): {out['stats']['vrp_mean']} pts, positiva {out['stats']['vrp_pos_pct']}% del tiempo")
print("\n== Señales ==")
print("  actual:", sg["current"])
for k, v in sg["stats"].items():
    print(f"  {k:9s} {v}")
print("  por estado:", sg["by_state"])
print(f"  corr(OVX, RV futura) = {out['stats']['corr_ovx_rvfwd']}  vs corr(RV pasada, RV futura) = {out['stats']['corr_rvpast_rvfwd']}")
