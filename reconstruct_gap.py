"""Reconstruye la regla entre el fin de los datos de la EIA (abril 2024) y el inicio del registro en vivo.

Yahoo no conserva los contratos CL vencidos, así que no hay C1–C4 para ese periodo. Aproximación:
  - Rentabilidad: precio SPOT del WTI (EIA vía FRED); los últimos días sin dato spot usan el futuro CL=F.
  - Señal: pendiente entre CL=F (cercano) y el primer contrato diferido que Yahoo sí conserva y que vence al
    menos 3 meses después del cercano (dic-2026 o los de 2027). Cercano > diferido = backwardation = condición.
  - Se continúa la operación que estuviera abierta al acabar los datos de la EIA.
Misma regla que el backtest (research_curve.TP/SL): objetivo, stop, salida en contango y 21 sesiones de espera
tras objetivo/stop. Al final escribe gcp/job/recon.json y, con --seed, el estado inicial del registro en vivo
(gcp/job/seed_state.json) para que la señal en vivo continúe esta historia.
Uso: python reconstruct_gap.py [--seed]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE / "gcp" / "job"))
import main as live  # noqa: E402  (calendario de vencimientos CME)
from research_curve import TP, SL, BE_TRIGGER, BE_STOP, momentum_filter  # noqa: E402

COOLDOWN, COST = 21, 0.0005
CODES = "FGHJKMNQUVXZ"
bt = json.loads((BASE / "gcp" / "job" / "backtest.json").read_text(encoding="utf-8"))
START = pd.Timestamp(bt["price"]["x"][-1])  # último dato EIA de futuros
LIVE_START = pd.Timestamp("2026-12-11")      # primera sesión que procesa el registro en vivo


def ltd_of(ticker: str) -> pd.Timestamp:
    m, y = CODES.index(ticker[2]) + 1, 2000 + int(ticker[3:5])
    return live.last_trade(y, m)


def load_spot() -> pd.Series:
    raw = sorted((BASE / "data" / "raw").iterdir())[-1]
    w = pd.read_csv(raw / "wti.csv")
    w.columns = ["d", "p"]
    w["d"] = pd.to_datetime(w["d"])
    w["p"] = pd.to_numeric(w["p"], errors="coerce")
    s = w.dropna().set_index("d")["p"]
    return s[s > 0]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    deferred = ["CLZ26.NYM"] + [f"CL{c}27.NYM" for c in CODES]
    raw = yf.download(["CL=F"] + deferred, start=(START - pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
                      interval="1d", progress=False, auto_adjust=False)
    close = raw["Close"].copy()
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    close = close[(close.index > START) & (close.index < LIVE_START)]
    f = close["CL=F"].dropna()
    f = f[f > 0]
    dates = f.index

    # señal: pendiente anualizada entre el cercano y el primer diferido disponible ≥ ~3 meses después
    carry = pd.Series(np.nan, index=dates)
    for d in dates:
        front_ltd = pd.Timestamp(live.contracts_from(d)[0]["ltd"])
        for t in deferred:
            lt = ltd_of(t)
            if lt >= front_ltd + pd.Timedelta(days=85) and np.isfinite(close.at[d, t]):
                carry[d] = np.log(f[d] / close.at[d, t]) / ((lt - front_ltd).days / 30.44) * 12
                break

    # rentabilidad: spot WTI; donde falte (últimos días), futuro CL=F
    spot = load_spot()
    r_spot = np.log(spot / spot.shift(1)).reindex(dates)
    r_fut = np.log(f / f.shift(1))
    r = r_spot.fillna(r_fut).fillna(0)
    n_spot = int(r_spot.notna().sum())
    wti = spot.reindex(dates).fillna(f)  # precio WTI spot (CL=F solo donde la EIA aún no publicó)

    oks = carry.shift(1) > 0
    oks.iloc[0] = bool(carry.iloc[0] > 0)  # primer día: sin dato previo, se usa el del propio día
    ok = oks.fillna(False).values
    hist = pd.concat([pd.Series(bt["price"]["y"], index=pd.to_datetime(bt["price"]["x"])), wti])
    flt = momentum_filter(hist).shift(1).reindex(dates).fillna(False).values  # momento 3m + MACD del día anterior
    idx = np.exp(r.cumsum()).values
    trades, in_t, wait, e_idx, e_date, e_px, armed = [], False, 0, None, None, None, False
    open0 = bt.get("open_at_end")
    if open0:  # continúa la operación abierta al final de la EIA (rentabilidad acumulada aprox. por la curva semanal)
        eq = pd.Series(bt["equity"]["s"], index=pd.to_datetime(bt["equity"]["x"]))
        acc = float(eq.iloc[-1] / eq[eq.index <= pd.Timestamp(open0["entry"])].iloc[-1])
        in_t, e_idx, e_date, e_px = True, 1.0 / acc, open0["entry"], open0["entry_px"]
        armed = acc - 1 >= BE_TRIGGER
    for i, d in enumerate(dates):
        cur = idx[i]
        if in_t:
            ret = cur / e_idx - 1
            stop = BE_STOP if armed else -SL
            lvl = stop if ret <= stop else TP if ret >= TP else None
            if lvl is not None or not ok[i]:
                rr = lvl if lvl is not None else ret
                trades.append({"entry": e_date, "exit": d.strftime("%Y-%m-%d"), "entry_px": e_px,
                               "exit_px": round(float(e_px * (1 + rr)), 2), "ret": round(rr * 100, 2),
                               "reason": ("objetivo" if lvl == TP else "stop protegido" if armed else "stop") if lvl is not None else "contango", "recon": True})
                in_t = False
                if lvl is not None:
                    wait = COOLDOWN
            elif ret >= BE_TRIGGER:
                armed = True
            continue
        wait = max(wait - 1, 0)
        if ok[i] and flt[i] and wait == 0:
            in_t, e_idx, e_date, e_px, armed = True, cur, d.strftime("%Y-%m-%d"), round(float(wti[d]), 2), False
    last = dates[-1]
    open_end = ({"entry": e_date, "entry_px": e_px, "ret_now": round(float(idx[-1] / e_idx - 1) * 100, 2)}
                if in_t else None)

    out = {"from": dates[0].strftime("%Y-%m-%d"), "to": last.strftime("%Y-%m-%d"), "trades": trades,
           "open_at_end": open_end, "pct_backwardation": round(float((carry > 0).mean() * 100), 1),
           "price": {"x": [d.strftime("%Y-%m-%d") for d in dates], "y": [round(float(v), 2) for v in wti.values]}, "rule": {"tp": TP * 100, "sl": SL * 100, "be_trigger": BE_TRIGGER * 100, "be_stop": BE_STOP * 100}, "spot_days": n_spot}
    (BASE / "gcp" / "job" / "recon.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"Periodo {out['from']} → {out['to']} · backwardation {out['pct_backwardation']} % · días con spot {n_spot}/{len(dates)}")
    for t in trades:
        print(f"  {t['entry']} → {t['exit']}  {t['entry_px']:7.2f} → {t['exit_px']:7.2f}  {t['ret']:+6.2f} %  {t['reason']}")
    print("Abierta al final:", open_end, "· espera pendiente:", wait)

    if "--seed" in sys.argv:
        # Estado inicial del registro en vivo = continuación de la reconstrucción al cierre de `last`
        cons = live.contracts_from(last)
        held = cons[0]["ticker"]
        hp = yf.download([held], start=last.strftime("%Y-%m-%d"), end=(last + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                         progress=False, auto_adjust=False)["Close"].iloc[-1]
        hp = float(hp.iloc[0] if hasattr(hp, "iloc") else hp)
        st = {"started": LIVE_START.strftime("%Y-%m-%d"), "last_date": last.strftime("%Y-%m-%d"),
              "held": held, "held_px": hp, "index": 1.0, "prev_ok": bool(carry.iloc[-1] > 0),
              "in_trade": in_t, "cooldown": wait, "trades": [], "seeded_from": "reconstrucción 2024–2026",
              "entry": ({"date": e_date, "index": round(1.0 / (1 + open_end["ret_now"] / 100), 6), "px": e_px,
                         "contract": "recon", "armed": armed} if in_t else None)}
        (BASE / "gcp" / "job" / "seed_state.json").write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        print("Estado semilla:", st)


if __name__ == "__main__":
    main()
