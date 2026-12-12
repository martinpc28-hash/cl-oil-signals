"""Rejilla de objetivo (TP) y stop (SL) para la estrategia carry solo largo en futuros CL (EIA 1986–2024).

Dos familias:
  A) Salida SOLO en TP o SL (cada operación termina exactamente en +TP o −SL).
  B) Salida en TP, SL o cuando la curva pasa a contango.
"Sin" = sin ese nivel. Tras cada salida por TP/SL se esperan 21 sesiones.
Se elige la combinación con mejor Sharpe en 1986–2005 y se reporta 2006–2024 sin reajustar.
Uso: python research_tpsl.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import research_curve as rc

TPS = [0.05, 0.075, 0.10, 0.15, 0.20, 0.30, None]
SLS = [0.05, 0.075, 0.10, 0.15, 0.20, None]
COOLDOWN = 21


def simulate(px, ok_raw, tp, sl, exit_on_signal):
    ok = ok_raw.shift(1).fillna(False).astype(bool).values
    p, n = px.values, len(px)
    daily = np.zeros(n)
    trades, in_t, e_px, wait = [], False, 0.0, 0
    for i in range(1, n):
        if in_t:
            r = p[i] / e_px - 1
            lvl = None
            if sl is not None and r <= -sl:
                lvl = -sl
            elif tp is not None and r >= tp:
                lvl = tp
            if lvl is not None:
                daily[i] = np.log(e_px * (1 + lvl) / p[i - 1]) - rc.COST
                trades.append(lvl)
                in_t, wait = False, COOLDOWN
                continue
            if exit_on_signal and not ok[i]:
                daily[i] = np.log(p[i] / p[i - 1]) - rc.COST
                trades.append(r)
                in_t = False
                continue
            daily[i] = np.log(p[i] / p[i - 1])
        else:
            wait = max(wait - 1, 0)
            if ok[i] and wait == 0:
                in_t, e_px = True, p[i]
                daily[i] -= rc.COST
    return pd.Series(daily, index=px.index), trades


def sr(x):
    s = x.std()
    return float(x.mean() / s * np.sqrt(252)) if s > 0 else 0.0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = rc.load_curve(rc.RAW)
    r, _ = rc.futures_returns(df)
    df = df.loc[r.index]
    idx = np.exp(r.cumsum())
    carry = np.log(df["c1"] / df["c4"]) * 4
    warm = np.log(idx / idx.shift(252)).notna()
    px, ok = idx[warm], (carry > 0)[warm]
    lab = lambda v: "sin" if v is None else f"{v*100:g}%"
    out = {}
    for fam, eos in [("A: salida solo en TP/SL", False), ("B: TP/SL + salida en contango", True)]:
        grid = []
        for tp in TPS:
            for sl in SLS:
                if not eos and tp is None and sl is None:
                    continue  # nunca saldría
                d, tr = simulate(px, ok, tp, sl, eos)
                ism, oosm = d.index <= rc.IS_END, d.index >= rc.OOS_START
                eq = np.exp(d[oosm].cumsum())
                grid.append({"tp": lab(tp), "sl": lab(sl), "is": round(sr(d[ism]), 2), "oos": round(sr(d[oosm]), 2),
                             "oos_cagr": round(float((eq.iloc[-1] ** (252 / oosm.sum()) - 1) * 100), 1),
                             "oos_dd": round(float((eq / eq.cummax() - 1).min() * 100), 1), "n": len(tr)})
        g = pd.DataFrame(grid)
        best = g.loc[g["is"].idxmax()]
        print(f"\n===== {fam} =====")
        for col, title in [("is", "Sharpe 1986–2005 (dentro de muestra)"), ("oos", "Sharpe 2006–2024 (fuera de muestra)")]:
            t = g.pivot(index="tp", columns="sl", values=col).reindex(index=[lab(v) for v in TPS], columns=[lab(v) for v in SLS])
            print(f"\n{title}  · filas = objetivo TP, columnas = stop SL")
            print(t.to_string(na_rep="  –"))
        print(f"\nElegida dentro de muestra: TP {best.tp}, SL {best.sl} → IS {best['is']}, OOS {best.oos} "
              f"(CAGR {best.oos_cagr} %, peor caída {best.oos_dd} %, {best.n} operaciones)")
        print(f"Mediana del Sharpe fuera de muestra en toda la rejilla: {g.oos.median():.2f} · máximo {g.oos.max():.2f}")
        out[fam] = {"grid": grid, "best_is": best.to_dict()}
    (rc.BASE / "data" / "research_tpsl.json").write_text(json.dumps(out, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
