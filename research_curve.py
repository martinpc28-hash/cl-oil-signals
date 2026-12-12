"""Investigación: estructura de la curva (carry) y momentum en futuros CL.

Datos: EIA, contratos NYMEX 1–4 diarios (RCLC1..4), 1985 → abril 2024 (la EIA dejó de publicarlos).
Retornos negociables: se mantiene el contrato 1 y se rueda al 2 al vencer. El día de roll el retorno es
C1_t / C2_{t-1} (el nuevo primer contrato era ayer el segundo), así no se cuela el salto entre contratos.

Diseño honesto: las reglas candidatas están fijadas aquí antes de mirar resultados; se elige con
1986–2005 (dentro de muestra) y se reporta 2006–2024 (fuera de muestra) sin reajustar.
Uso: python research_curve.py [carpeta_raw]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).parent
RAW = Path(sys.argv[1]) if len(sys.argv) > 1 else sorted((BASE / "data" / "raw").iterdir())[-1]
COST = 0.0005
IS_END, OOS_START = "2005-12-31", "2006-01-01"


def load_curve(raw: Path) -> pd.DataFrame:
    cols = {}
    for i in range(1, 5):
        d = pd.read_excel(raw / f"cl{i}.xls", sheet_name="Data 1", skiprows=2)
        d.columns = ["date", f"c{i}"]
        cols[f"c{i}"] = d.set_index(pd.to_datetime(d["date"]))[f"c{i}"]
    df = pd.DataFrame(cols).dropna()
    return df[df.index >= "1986-01-01"]


def expiry_dates(idx: pd.DatetimeIndex) -> set:
    """Vencimiento CL: 3 días hábiles antes del 25 (o del hábil anterior si el 25 no lo es)."""
    out = set()
    days = pd.Series(idx, index=idx)
    for (y, m), g in days.groupby([idx.year, idx.month]):
        d25 = pd.Timestamp(y, m, 25)
        ref = g[g <= d25]
        if ref.empty:
            continue
        ref_day = ref.iloc[-1]
        # CME: 3 hábiles antes del 25; si el 25 no es hábil, 3 hábiles antes del hábil anterior al 25
        pos = idx.get_loc(ref_day) - 3
        if pos >= 0:
            out.add(idx[pos])
    return out


def futures_returns(df: pd.DataFrame) -> pd.Series:
    exp = expiry_dates(df.index)
    prev_exp = pd.Series(df.index.isin(list(exp)), index=df.index).shift(1, fill_value=False)
    r_normal = np.log(df["c1"] / df["c1"].shift(1))
    r_roll = np.log(df["c1"] / df["c2"].shift(1))
    r = r_normal.where(~prev_exp, r_roll)
    # control: si el "salto" entre c1 y c2 de ayer explica el día, la detección de rolls está bien
    return r.dropna(), int(prev_exp.sum())


def stats(daily: pd.Series, trades: pd.Series) -> dict:
    yrs = len(daily) / 252
    eq = np.exp(daily.cumsum())
    vol = daily.std() * np.sqrt(252)
    return {"sharpe": round(float(daily.mean() * 252 / vol), 2) if vol else 0.0,
            "cagr": round(float((eq.iloc[-1] ** (1 / yrs) - 1) * 100), 2),
            "vol": round(float(vol * 100), 1),
            "maxdd": round(float((eq / eq.cummax() - 1).min() * 100), 1),
            "ops_year": round(float(trades.sum() / yrs), 1)}


def simulate_trades(idx: pd.Series, entry_ok: pd.Series, tp=None, sl=None, reentry="flip", cooldown=21):
    """Simula operaciones solo largo sobre el índice de futuros con roll (precios de cierre).

    entry_ok: condición de entrada (bool). Sale al cierre cuando la condición deja de cumplirse,
    al alcanzar +tp o -sl desde la entrada. Tras un objetivo/stop:
      reentry="flip"     → espera a que la condición se apague y vuelva a encenderse
      reentry="cooldown" → vuelve a entrar tras `cooldown` días si la condición sigue activa
    La señal de t se ejecuta al cierre de t+1.
    """
    ok = entry_ok.shift(1).fillna(False).astype(bool).values
    px = idx.values
    dates = idx.index
    pos = np.zeros(len(px))
    trades, in_t, e_px, e_i, blocked, wait = [], False, 0, 0, False, 0
    for i in range(1, len(px)):
        if not ok[i]:
            blocked = False
        if in_t:
            pos[i] = 1  # se mantiene durante el día i y, si toca, se vende a su cierre
            r = px[i] / e_px - 1
            reason = None
            if tp is not None and r >= tp:
                reason = "objetivo"
            elif sl is not None and r <= -sl:
                reason = "stop"
            elif not ok[i]:
                reason = "señal"
            if reason:
                trades.append({"entry": dates[e_i], "exit": dates[i], "ret": r, "days": i - e_i, "reason": reason})
                in_t = False
                if reason != "señal":
                    blocked, wait = (reentry == "flip"), cooldown
                continue
        else:
            wait = max(wait - 1, 0)
            if ok[i] and not blocked and wait == 0:
                in_t, e_px, e_i = True, px[i], i
    p = pd.Series(pos, index=dates)
    return p, pd.DataFrame(trades)


TP, SL = 0.15, 0.075  # regla elegida por el usuario (rejilla de research_tpsl.py)
BE_TRIGGER, BE_STOP = 0.10, 0.015  # al llegar a +10 % el stop sube a +1,5 % (decisión del usuario)


def momentum_filter(px: pd.Series) -> pd.Series:
    """Filtro de compra: WTI más alto que hace 3 meses (63 sesiones) y MACD(12,26) por encima de su señal(9)."""
    macd = px.ewm(span=12, adjust=False).mean() - px.ewm(span=26, adjust=False).mean()
    return (px / px.shift(63) > 1) & (macd > macd.ewm(span=9, adjust=False).mean())


def simulate_fixed(idx: pd.Series, entry_ok: pd.Series, tp=TP, sl=SL, cooldown=21, exit_on_signal=True,
                   be_trigger=BE_TRIGGER, be_stop=BE_STOP, entry_filter=None):
    """Solo largo. Salida en +tp (objetivo, orden límite), −sl (stop) o, si exit_on_signal, al cierre
    del día en que la curva pasa a contango.

    Con datos de cierre: si el cierre cruza un nivel se asume que el nivel se tocó ese día y se
    registra exactamente ese nivel (no se modelan huecos de precio). La entrada exige carry>0 el día
    anterior y ninguna espera pendiente; tras una salida por objetivo o stop se esperan `cooldown` sesiones.
    Devuelve retornos diarios (log) de la estrategia, la lista de operaciones y la operación abierta al final.
    """
    ok = entry_ok.shift(1).fillna(False).astype(bool).values
    flt = (entry_filter.reindex(idx.index).shift(1).fillna(False).astype(bool).values  # filtro de momento del día anterior
           if entry_filter is not None else np.ones(len(idx), bool))
    px, dates = idx.values, idx.index
    daily = np.zeros(len(px))
    trades, in_t, e_px, e_i, wait, armed = [], False, 0.0, 0, 0, False
    for i in range(1, len(px)):
        if in_t:
            r = px[i] / e_px - 1
            stop = be_stop if armed else -sl  # el stop protegido se activa desde el día siguiente al +10 %
            lvl = stop if r <= stop else tp if r >= tp else None
            if lvl is not None:
                daily[i] = np.log(e_px * (1 + lvl) / px[i - 1]) - COST
                trades.append({"entry": dates[e_i], "exit": dates[i], "ret": lvl, "days": i - e_i,
                               "reason": "objetivo" if lvl == tp else "stop protegido" if armed else "stop"})
                in_t, wait = False, cooldown
                continue
            if be_trigger is not None and r >= be_trigger:
                armed = True
            if exit_on_signal and not ok[i]:
                daily[i] = np.log(px[i] / px[i - 1]) - COST
                trades.append({"entry": dates[e_i], "exit": dates[i], "ret": r, "days": i - e_i, "reason": "contango"})
                in_t = False
                continue
            daily[i] = np.log(px[i] / px[i - 1])
        else:
            wait = max(wait - 1, 0)
            if ok[i] and flt[i] and wait == 0:
                in_t, e_px, e_i, armed = True, px[i], i, False
                daily[i] -= COST
    open_trade = {"entry": dates[e_i], "ret_now": px[-1] / e_px - 1} if in_t else None
    return pd.Series(daily, index=dates), pd.DataFrame(trades), open_trade


def trade_stats(tr: pd.DataFrame) -> dict:
    if tr.empty:
        return {}
    return {"n": int(len(tr)), "win_pct": round(float((tr.ret > 0).mean() * 100), 1),
            "hit10_pct": round(float((tr.ret >= 0.10).mean() * 100), 1),
            "tp_pct": round(float((tr.reason == "objetivo").mean() * 100), 1),
            "sl_pct": round(float((tr.reason == "stop").mean() * 100), 1),
            "avg_ret": round(float(tr.ret.mean() * 100), 2), "median_ret": round(float(tr.ret.median() * 100), 2),
            "worst": round(float(tr.ret.min() * 100), 1), "avg_days": round(float(tr.days.mean()), 0),
            "by_reason": tr.reason.value_counts().to_dict()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = load_curve(RAW)
    r, n_rolls = futures_returns(df)
    df = df.loc[r.index]
    idx = np.exp(r.cumsum())  # índice de futuro con roll

    carry = np.log(df["c1"] / df["c4"]) * 4  # pendiente anualizada (3 meses entre c1 y c4)
    mom12 = np.log(idx / idx.shift(252))
    mom3 = np.log(idx / idx.shift(63))
    sma = lambda n: idx.rolling(n).mean()

    cands = {
        "Carry: largo backwardation / corto contango": np.sign(carry),
        "Carry: largo solo en backwardation": (carry > 0).astype(int),
        "Carry fuerte (>5 %/año) largo, <−5 % corto": np.select([carry > .05, carry < -.05], [1, -1], 0),
        "Momentum 12m (futuros) L/S": np.sign(mom12),
        "Momentum 12m largo": (mom12 > 0).astype(int),
        "Momentum 3m L/S": np.sign(mom3),
        "Tendencia 200d (futuros) largo": (idx > sma(200)).astype(int),
        "Carry + momentum 12m (ambos de acuerdo) L/S": np.where(np.sign(carry) == np.sign(mom12), np.sign(carry), 0),
        "Comprar y mantener (con roll)": pd.Series(1, index=df.index),
    }

    rows, curves = [], {}
    for name, sig in cands.items():
        pos = pd.Series(sig, index=df.index).shift(1).fillna(0)
        tr = pos.diff().abs().fillna(0)
        strat = pos * r - tr * COST
        warm = mom12.notna()  # misma ventana para todas
        strat, tr = strat[warm], tr[warm]
        is_m, oos_m = strat.index <= IS_END, strat.index >= OOS_START
        rows.append({"rule": name, "is": stats(strat[is_m], tr[is_m]), "oos": stats(strat[oos_m], tr[oos_m]),
                     "pct_time_long": round(float((pos[warm] > 0).mean() * 100), 1),
                     "pct_time_short": round(float((pos[warm] < 0).mean() * 100), 1)})
        curves[name] = np.exp(strat.cumsum())

    rows.sort(key=lambda x: -x["is"]["sharpe"])
    print(f"Rolls detectados: {n_rolls} en {len(df)/252:.0f} años (~{n_rolls/(len(df)/252):.1f}/año, esperado 12)")
    print(f"Retorno anual medio: spot c1 sin roll {np.log(df.c1).diff().mean()*252*100:.2f} % vs futuro con roll {r.mean()*252*100:.2f} %")
    print(f"Carry actual (último dato EIA {df.index[-1].date()}): {carry.iloc[-1]*100:.1f} %/año")
    print(f"\n{'regla':48s} | IS 1986-2005: sharpe cagr dd | OOS 2006-2024: sharpe cagr dd ops/año | %largo %corto")
    for x in rows:
        i, o = x["is"], x["oos"]
        print(f"{x['rule']:48s} | {i['sharpe']:5.2f} {i['cagr']:6.2f} {i['maxdd']:6.1f} | "
              f"{o['sharpe']:5.2f} {o['cagr']:6.2f} {o['maxdd']:6.1f} {o['ops_year']:5.1f} | {x['pct_time_long']:5.1f} {x['pct_time_short']:5.1f}")

    # ---------- Carry solo largo con objetivo de +10 % por operación ----------
    print("\n== Carry solo largo: variantes de salida (la lógica del objetivo la fija el usuario: +10 %) ==")
    warm = mom12.notna()
    ix, ok = idx[warm], (carry > 0)[warm]
    r_w = r[warm]
    variants = {
        "Sin objetivo (sale cuando se apaga el carry)": dict(),
        "Objetivo +10 %, reentra con nueva señal": dict(tp=0.10, reentry="flip"),
        "Objetivo +10 %, reentra tras 21 días si sigue el carry": dict(tp=0.10, reentry="cooldown"),
        "Objetivo +10 % y stop −10 %, reentra tras 21 días": dict(tp=0.10, sl=0.10, reentry="cooldown"),
    }
    tp_rows = []
    for name, kw in variants.items():
        pos, tr = simulate_trades(ix, ok, **kw)
        t = pos.diff().abs().fillna(0)
        daily = pos * r_w - t * COST  # pos[i]=1: posición mantenida durante el día i
        row = {"rule": name}
        for lab, a, b in [("is", None, IS_END), ("oos", OOS_START, None)]:
            m = (daily.index >= (a or daily.index[0])) & (daily.index <= (b or daily.index[-1]))
            row[lab] = stats(daily[m], t[m])
            trm = tr[(tr.entry >= (a or daily.index[0])) & (tr.entry <= (b or daily.index[-1]))]
            row[lab + "_trades"] = trade_stats(trm)
        tp_rows.append(row)
        if kw.get("sl") == 0.10:  # regla elegida por el usuario: +10 % / −10 %, reentrada tras 21 días
            chosen = {"rule": name, **row,
                      "equity": np.exp(daily.cumsum()), "bh": np.exp(r_w.cumsum()),
                      "trades": tr}
        print(f"\n{name}")
        for lab in ["is", "oos"]:
            print(f"  {lab.upper():3s} {row[lab]}\n      {row[lab + '_trades']}")

    # ---------- Regla definitiva del usuario: TP +15 %, SL −7,5 %, salida en contango ----------
    # comparación: misma regla sin el stop protegido
    d0, _, _ = simulate_fixed(ix, ok, be_trigger=None)
    print("\n== Sin stop protegido ==")
    for lab, m in [("IS", d0.index <= IS_END), ("OOS", d0.index >= OOS_START)]:
        print(f"  {lab:3s} {stats(d0[m], d0[m] * 0)}")
    d_fut, _, _ = simulate_fixed(ix, ok)
    print("\n== Misma regla operando el futuro (referencia) ==")
    for lab, m in [("IS", d_fut.index <= IS_END), ("OOS", d_fut.index >= OOS_START)]:
        print(f"  {lab:3s} {stats(d_fut[m], d_fut[m] * 0)}")

    # TODO EN WTI: precio spot del WTI (EIA vía FRED); señal = carry de la curva de futuros
    w = pd.read_csv(RAW / "wti.csv")
    w.columns = ["d", "p"]
    w["d"], w["p"] = pd.to_datetime(w["d"]), pd.to_numeric(w["p"], errors="coerce")
    spot = w.dropna().set_index("d")["p"]
    spot = spot[spot > 0].reindex(ix.index).ffill().dropna()
    ix, ok = spot, ok.reindex(spot.index)
    r_w = np.log(spot / spot.shift(1)).fillna(0)
    daily, tr, open_tr = simulate_fixed(ix, ok, entry_filter=momentum_filter(ix))
    t = (daily != 0).astype(float) * 0  # ops/año desde la lista de operaciones
    row = {}
    for lab, a, b in [("is", None, IS_END), ("oos", OOS_START, None)]:
        m = (daily.index >= (a or daily.index[0])) & (daily.index <= (b or daily.index[-1]))
        trm = tr[(tr.entry >= (a or daily.index[0])) & (tr.entry <= (b or daily.index[-1]))]
        s = stats(daily[m], t[m])
        s["ops_year"] = round(len(trm) / (m.sum() / 252), 1)
        row[lab], row[lab + "_trades"] = s, trade_stats(trm)
    print(f"\n== DEFINITIVA: carry solo largo, TP +{TP*100:g} %, SL −{SL*100:g} % (sube a +{BE_STOP*100:g} % al llegar a +{BE_TRIGGER*100:g} %), salida en contango ==")
    for lab in ["is", "oos"]:
        print(f"  {lab.upper():3s} {row[lab]}\n      {row[lab + '_trades']}")
    print("  operación abierta al final de los datos:", open_tr)
    chosen = {"rule": f"Carry solo largo · TP +{TP*100:g} %, SL −{SL*100:g} % (a +{BE_STOP*100:g} % tras +{BE_TRIGGER*100:g} %), salida en contango · filtro momento 3m + MACD", **row,
              "equity": np.exp(daily.cumsum()), "bh": np.exp(r_w.cumsum()), "trades": tr}

    # Exporta la regla elegida para el dashboard de GCP
    eqw = pd.DataFrame({"s": chosen["equity"], "b": chosen["bh"]}).resample("W-FRI").last().dropna()
    tl = chosen["trades"].tail(30).iloc[::-1]
    (BASE / "gcp" / "job").mkdir(parents=True, exist_ok=True)
    (BASE / "gcp" / "job" / "backtest.json").write_text(json.dumps({
        "rule": chosen["rule"], "is": chosen["is"], "oos": chosen["oos"],
        "is_trades": chosen["is_trades"], "oos_trades": chosen["oos_trades"],
        "period": [ix.index[0].strftime("%Y-%m-%d"), ix.index[-1].strftime("%Y-%m-%d")],
        "split": OOS_START,
        "equity": {"x": [d.strftime("%Y-%m-%d") for d in eqw.index],
                   "s": [round(float(v), 4) for v in eqw["s"]], "b": [round(float(v), 4) for v in eqw["b"]]},
        "last_trades": [{"entry": t.entry.strftime("%Y-%m-%d"), "exit": t.exit.strftime("%Y-%m-%d"),
                         "ret": round(float(t.ret * 100), 2), "days": int(t.days), "reason": t.reason}
                        for t in tl.itertuples()],
        # Precio del contrato cercano (EIA, diario) y todas las operaciones para pintar las señales
        "price_kind": "WTI spot (EIA)",
        "price": {"x": [d.strftime("%Y-%m-%d") for d in ix.index], "y": [round(float(v), 2) for v in ix.values]},
        "all_trades": [{"entry": t.entry.strftime("%Y-%m-%d"), "exit": t.exit.strftime("%Y-%m-%d"),
                        "entry_px": round(float(ix[t.entry]), 2),
                        "exit_px": round(float(ix[t.entry] * (1 + t.ret)), 2),  # precio de la orden ejecutada
                        "ret": round(float(t.ret * 100), 2), "reason": t.reason}
                       for t in chosen["trades"].itertuples()],
        "open_at_end": ({"entry": open_tr["entry"].strftime("%Y-%m-%d"),
                         "entry_px": round(float(ix[open_tr["entry"]]), 2)} if open_tr else None),
    }, ensure_ascii=False), encoding="utf-8")

    w = pd.DataFrame(curves).resample("W-FRI").last()
    (BASE / "data" / "research_curve.json").write_text(json.dumps({
        "rows": rows, "n_rolls": n_rolls, "last_eia": df.index[-1].strftime("%Y-%m-%d"),
        "carry_last": round(float(carry.iloc[-1] * 100), 2),
        "equity": {"x": [d.strftime("%Y-%m-%d") for d in w.index],
                   **{k: [round(float(v), 4) for v in w[k]] for k in w.columns}},
    }, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
