"""Búsqueda de una estrategia con Sharpe ≥ 1 sobre el precio SPOT del WTI (EIA, 1986 → hoy).

Para que el resultado sea creíble, la familia de candidatas se fija aquí ANTES de ver resultados y se evalúa de
tres formas:
  1. Dentro de muestra (1987–2005) y fuera de muestra (2006–hoy), eligiendo con la primera.
  2. Walk-forward anual: cada enero se elige la candidata con mejor Sharpe en los 10 años anteriores
     y se aplica ese año. Su Sharpe es lo que esta búsqueda habría dado realmente en tiempo real.
  3. Sharpe deflactado (Bailey y López de Prado): probabilidad de que el mejor Sharpe no sea suerte,
     teniendo en cuenta cuántas candidatas se probaron.

Convenciones: señal al cierre de t → posición durante t+1; 5 pb por unidad de cambio de posición;
las posiciones con objetivo de volatilidad se limitan a 2× de apalancamiento.
El spot no se negocia directamente (se usaría el futuro), así que es un ejercicio de investigación.
Uso: python research_spot.py [carpeta_raw]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((BASE / "data" / "raw").iterdir())[-1]
COST, IS_END, OOS_START = 0.0005, "2005-12-31", "2006-01-01"
VOL_TARGET, MAX_LEV = 0.25, 2.0


def load_spot() -> pd.Series:
    w = pd.read_csv(RAW / "wti.csv")
    w.columns = ["date", "px"]
    w["date"] = pd.to_datetime(w["date"])
    w["px"] = pd.to_numeric(w["px"], errors="coerce")
    s = w.dropna().set_index("date")["px"]
    return s[s > 0]  # excluye el precio negativo del 20/4/2020


def candidates(px: pd.Series) -> dict[str, pd.Series]:
    lp = np.log(px)
    sma = lambda k: px.rolling(k).mean()
    c = {}
    for k in (21, 63, 126, 252):
        m = lp - lp.shift(k)
        c[f"Momentum {k}d L/S"] = np.sign(m)
        c[f"Momentum {k}d largo"] = (m > 0).astype(float)
    for f, s in ((10, 50), (20, 100), (50, 200)):
        c[f"Cruce medias {f}/{s} L/S"] = np.sign(sma(f) - sma(s))
        c[f"Cruce medias {f}/{s} largo"] = (sma(f) > sma(s)).astype(float)
    hi55, lo20, lo55, hi20 = px.rolling(55).max(), px.rolling(20).min(), px.rolling(55).min(), px.rolling(20).max()
    don = pd.Series(np.nan, index=px.index)
    don[px >= hi55] = 1
    don[px <= lo55] = -1
    don[(don.isna()) & (px <= lo20)] = 0
    c["Ruptura Donchian 55/20 L/S"] = don.ffill().fillna(0)
    z = (px - px.rolling(20).mean()) / px.rolling(20).std()
    c["Reversión z-score 20d L/S"] = pd.Series(np.select([z < -1.5, z > 1.5], [1.0, -1.0], np.nan), index=px.index).ffill().where(z.abs() > 0.25, 0).fillna(0)
    d = px.diff()
    rsi2 = 100 - 100 / (1 + d.clip(lower=0).rolling(2).mean() / (-d.clip(upper=0)).rolling(2).mean())
    c["RSI(2) < 10 largo 5 días"] = (rsi2 < 10).astype(float).rolling(5, min_periods=1).max()
    # conjunto: media de todas las señales de tendencia L/S (robusto por diversificación de horizontes)
    trend = [c[f"Momentum {k}d L/S"] for k in (21, 63, 126, 252)] + [c[f"Cruce medias {f}/{s} L/S"] for f, s in ((10, 50), (20, 100), (50, 200))]
    c["Conjunto de tendencia (7 señales)"] = pd.concat(trend, axis=1).mean(axis=1)
    # versiones con objetivo de volatilidad
    ret = lp.diff()
    vol = ret.rolling(20).std() * math.sqrt(252)
    scale = (VOL_TARGET / vol).clip(upper=MAX_LEV)
    for k in list(c):
        c[k + " · vol 25 %"] = c[k] * scale
    return {k: v.fillna(0) for k, v in c.items()}


def run(sig: pd.Series, ret: pd.Series) -> pd.Series:
    pos = sig.shift(1).fillna(0)
    return pos * ret - pos.diff().abs().fillna(0) * COST


def sharpe(x: pd.Series) -> float:
    s = x.std()
    return float(x.mean() / s * math.sqrt(252)) if s > 0 else 0.0


def stats(x: pd.Series) -> dict:
    eq = np.exp(x.cumsum())
    yrs = len(x) / 252
    return {"sharpe": round(sharpe(x), 2), "cagr": round(float((eq.iloc[-1] ** (1 / yrs) - 1) * 100), 2),
            "vol": round(float(x.std() * math.sqrt(252) * 100), 1),
            "maxdd": round(float((eq / eq.cummax() - 1).min() * 100), 1)}


def deflated_sharpe(sr_best_daily: float, n_trials: int, T: int, skew: float, kurt: float, sr_var: float) -> float:
    """Probabilidad (0–1) de que el Sharpe del mejor no se deba a haber probado n_trials (Bailey & López de Prado 2014)."""
    from statistics import NormalDist
    N = NormalDist()
    emc = 0.5772156649
    sr0 = math.sqrt(sr_var) * ((1 - emc) * N.inv_cdf(1 - 1 / n_trials) + emc * N.inv_cdf(1 - 1 / (n_trials * math.e)))
    z = (sr_best_daily - sr0) * math.sqrt(T - 1) / math.sqrt(1 - skew * sr_best_daily + (kurt - 1) / 4 * sr_best_daily ** 2)
    return N.cdf(z)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    px = load_spot()
    ret = np.log(px).diff().fillna(0)
    C = candidates(px)
    start = px.index[0] + pd.Timedelta(days=400)  # calentamiento común
    R = pd.DataFrame({k: run(v, ret) for k, v in C.items()})[start:]
    ism, oosm = R.index <= IS_END, R.index >= OOS_START
    rows = [{"rule": k, "is": stats(R.loc[ism, k]), "oos": stats(R.loc[oosm, k]), "all": stats(R[k])} for k in R]
    rows.append({"rule": "Comprar y mantener (spot)", "is": stats(ret[start:][ism]), "oos": stats(ret[start:][oosm]), "all": stats(ret[start:])})
    rows.sort(key=lambda r: -r["is"]["sharpe"])

    # walk-forward anual con ventana de 10 años
    years = sorted(set(R.index.year))
    wf, picks = [], []
    for y in years:
        train = R[(R.index.year >= y - 10) & (R.index.year < y)]
        if train.index.year.nunique() < 10:
            continue
        best = train.apply(sharpe).idxmax()
        picks.append((y, best))
        wf.append(R.loc[R.index.year == y, best])
    wf = pd.concat(wf)

    # Sharpe deflactado del mejor candidato en TODA la muestra (lo que haría una búsqueda ingenua)
    full_sr = R.apply(lambda x: x.mean() / x.std())
    best_full = full_sr.idxmax()
    x = R[best_full]
    dsr = deflated_sharpe(full_sr.max(), len(R.columns), len(x), float(x.skew()), float(x.kurt() + 3), float(full_sr.var()))

    print(f"Datos spot WTI (EIA vía FRED): {px.index[0].date()} → {px.index[-1].date()} · {len(R.columns)} candidatas fijadas de antemano\n")
    print(f"{'regla':44s} | IS 1987–2005 sharpe cagr dd | OOS 2006–hoy sharpe cagr dd")
    for r in rows:
        i, o = r["is"], r["oos"]
        print(f"{r['rule']:44s} | {i['sharpe']:5.2f} {i['cagr']:6.1f} {i['maxdd']:6.1f} | {o['sharpe']:5.2f} {o['cagr']:6.1f} {o['maxdd']:6.1f}")
    best_is = rows[0]["rule"]
    print(f"\nElegida dentro de muestra: {best_is} → OOS {rows[0]['oos']}")
    print(f"Mejor OOS a posteriori (no elegible honestamente): {max(rows, key=lambda r: r['oos']['sharpe'])['rule']}")
    print(f"\nWalk-forward anual (ventana 10 años) {wf.index[0].year}–{wf.index[-1].year}: {stats(wf)}")
    print("  elecciones por año:", ", ".join(f"{y}:{b.split(' ')[0]}" for y, b in picks[-12:]))
    print(f"\nMejor en toda la muestra: {best_full} · Sharpe {sharpe(R[best_full]):.2f} · Sharpe deflactado (prob. de que no sea suerte) {dsr*100:.0f} %")
    n1 = sum(1 for r in rows if r["oos"]["sharpe"] >= 1)
    print(f"Candidatas con Sharpe ≥ 1 fuera de muestra: {n1} de {len(rows)}")

    (BASE / "data" / "research_spot.json").write_text(json.dumps({
        "rows": rows, "walk_forward": stats(wf), "picks": picks, "best_is": best_is,
        "best_full": best_full, "deflated_sharpe": round(dsr, 3), "n_candidates": len(R.columns)},
        ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
