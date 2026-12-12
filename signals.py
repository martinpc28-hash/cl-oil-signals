"""Señales de compra/venta para CL (WTI) basadas en reglas, con backtest sin anticipación.

Reglas (cada una vota +1 / 0 / -1, calculadas solo con datos disponibles ese día):
  1. Tendencia: precio vs media móvil de 100 días.            >  : +1   <  : -1
  2. Miedo (OVX): percentil del OVX con historia expansiva.   >= 80 y el precio cayó >10 % en 21 d: +1 (capitulación)
                                                               <= 20 (complacencia): 0 / no suma
  3. Inventarios vs media de 5 años (con retraso de publicación de 6 días):
                                                               < -3 %: +1   > +3 %: -1
Puntuación = suma.  >= 2 → COMPRA (largo)   <= -1 → VENTA (corto)   resto → NEUTRAL (fuera)
La posición se toma al cierre del día siguiente a la señal (1 día de retraso) con 5 pb de coste por cambio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COST = 0.0005  # 5 pb por cada cambio de posición
LABELS = {1: "COMPRA", 0: "NEUTRAL", -1: "VENTA"}


def build_features(wti: pd.Series, ovx: pd.Series, stocks_dev: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"px": wti}).dropna()
    df["ovx"] = ovx.reindex(df.index).ffill(limit=3)
    df["sma100"] = df["px"].rolling(100).mean()
    df["ret21"] = df["px"] / df["px"].shift(21) - 1
    # percentil expansivo del OVX (solo historia pasada, mínimo 1 año)
    df["ovx_pct"] = df["ovx"].expanding(252).rank(pct=True) * 100
    # inventarios: fecha del dato = viernes; disponible el miércoles siguiente → desplazar 6 días
    inv = stocks_dev.copy()
    inv.index = inv.index + pd.Timedelta(days=6)
    df["inv_dev"] = inv.reindex(df.index, method="ffill")
    return df.dropna(subset=["ovx", "sma100", "ovx_pct"])


def score(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["r_trend"] = np.sign(df["px"] - df["sma100"]).astype(int)
    df["r_fear"] = ((df["ovx_pct"] >= 80) & (df["ret21"] <= -0.10)).astype(int)
    df["r_inv"] = np.select([df["inv_dev"] < -3, df["inv_dev"] > 3], [1, -1], 0)
    df["score"] = df["r_trend"] + df["r_fear"] + df["r_inv"]
    df["signal"] = np.select([df["score"] >= 2, df["score"] <= -1], [1, -1], 0)
    return df


def backtest(df: pd.DataFrame, col: str = "signal") -> pd.DataFrame:
    ret = np.log(df["px"]).diff().fillna(0)
    pos = df[col].shift(1).fillna(0)  # señal al cierre de t → posición durante t+1
    trades = pos.diff().abs().fillna(0)
    strat = pos * ret - trades * COST
    return pd.DataFrame({"pos": pos, "ret": ret, "strat": strat, "trades": trades})


def stats(daily: pd.Series, trades: pd.Series | None = None) -> dict:
    daily = daily.dropna()
    yrs = len(daily) / 252
    eq = np.exp(daily.cumsum())
    dd = eq / eq.cummax() - 1
    vol = daily.std() * np.sqrt(252)
    out = {
        "cagr": round(float((eq.iloc[-1] ** (1 / yrs) - 1) * 100), 2),
        "vol": round(float(vol * 100), 2),
        "sharpe": round(float(daily.mean() * 252 / vol), 2) if vol else None,
        "maxdd": round(float(dd.min() * 100), 2),
        "years": round(yrs, 1),
    }
    if trades is not None:
        out["trades_per_year"] = round(float(trades.sum() / yrs), 1)
    return out


def trade_log(df: pd.DataFrame) -> list[dict]:
    """Lista de cambios de señal con retorno de cada tramo."""
    sig = df["signal"]
    chg = sig.ne(sig.shift()).cumsum()
    rows = []
    for _, g in df.groupby(chg):
        s = int(g["signal"].iloc[0])
        p0, p1 = g["px"].iloc[0], g["px"].iloc[-1]
        r = (p1 / p0 - 1) * 100 * (s if s else 0)
        rows.append({"start": g.index[0].strftime("%Y-%m-%d"), "end": g.index[-1].strftime("%Y-%m-%d"),
                     "signal": LABELS[s], "days": int(len(g)), "px0": round(float(p0), 2),
                     "px1": round(float(p1), 2), "ret": round(float(r), 2)})
    return rows


def run(wti: pd.Series, ovx: pd.Series, stocks_dev: pd.Series) -> dict:
    df = score(build_features(wti, ovx, stocks_dev))
    bt = backtest(df)
    res = {"combined": stats(bt["strat"], bt["trades"]), "buy_hold": stats(bt["ret"])}
    for rule in ["r_trend", "r_fear", "r_inv"]:
        sub = backtest(df.assign(tmp=df[rule]), "tmp")
        res[rule] = stats(sub["strat"], sub["trades"])
    # rendimiento por estado de señal (retorno medio anualizado del WTI mientras la señal estaba activa)
    by_state = {}
    for s, lab in LABELS.items():
        m = bt["pos"] == s
        by_state[lab] = {"days_pct": round(float(m.mean() * 100), 1),
                         "ann_ret": round(float(bt.loc[m, "ret"].mean() * 252 * 100), 2) if m.any() else None}
    eq = pd.DataFrame({"strat": np.exp(bt["strat"].cumsum()), "bh": np.exp(bt["ret"].cumsum())})
    last = df.iloc[-1]
    log = trade_log(df)
    current = {
        "date": df.index[-1].strftime("%Y-%m-%d"),
        "signal": LABELS[int(last["signal"])],
        "score": int(last["score"]),
        "since": log[-1]["start"],
        "px": round(float(last["px"]), 2),
        "sma100": round(float(last["sma100"]), 2),
        "ovx_pct": round(float(last["ovx_pct"]), 1),
        "ret21": round(float(last["ret21"] * 100), 2),
        "inv_dev": round(float(last["inv_dev"]), 2),
        "rules": {"trend": int(last["r_trend"]), "fear": int(last["r_fear"]), "inv": int(last["r_inv"])},
        "prev_signal": LABELS[int(df["signal"].iloc[-2])],
    }
    return {"current": current, "stats": res, "by_state": by_state, "trades": log[-25:][::-1],
            "equity": eq, "signal_series": df["signal"], "start": df.index[0].strftime("%Y-%m-%d")}
