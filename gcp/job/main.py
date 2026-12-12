"""Job diario de señales CL (WTI): carry + momento 3 meses + MACD, objetivo +15 %, stop −7,5 % (+1,5 % tras +10 %) y salida en contango.

Regla (igual que simulate_fixed en research_curve.py):
  - Condición: carry > 0 el día anterior (backwardation: ln(C1/C4)*4 > 0).
  - Entrada al cierre si la condición se cumple, el WTI está más alto que hace 3 meses, el MACD está por encima de su señal (ambos del día anterior) y no hay espera pendiente.
  - Salida al tocar +15 % (objetivo, orden límite) o −7,5 % (stop), con el máximo y el mínimo del día;
    o al cierre del día en que la curva pasa a contango.
  - Tras una salida por objetivo o stop: 21 sesiones de espera antes de volver a entrar.
  - El P&L se mide sobre el contrato mantenido, que se rueda al siguiente 2 sesiones antes del vencimiento.

Estado y resultados en GCS (BUCKET): state.json, history.csv, index.html, latest.json.
Cada cambio de señal escribe un log con event=SIGNAL_CHANGE (dispara el email de Cloud Monitoring).
Solo genera señales: no ejecuta operaciones.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from pandas.tseries.holiday import GoodFriday, USFederalHolidayCalendar
from pandas.tseries.offsets import CustomBusinessDay

BUCKET = os.environ.get("BUCKET", "")
LOCAL = os.environ.get("LOCAL_DIR")  # para pruebas sin GCS
HERE = Path(__file__).parent
TP, SL, COOLDOWN = 0.15, 0.075, 21  # objetivo +15 %, stop −7,5 %, espera tras objetivo/stop
BE_TRIGGER, BE_STOP = 0.10, 0.015    # al tocar +10 % el stop sube a +1,5 %


def momentum_filter(px: pd.Series) -> pd.Series:
    """Filtro de compra (igual que research_curve.momentum_filter): WTI más alto que hace 63 sesiones
    y MACD(12,26) por encima de su señal(9)."""
    macd = px.ewm(span=12, adjust=False).mean() - px.ewm(span=26, adjust=False).mean()
    return (px / px.shift(63) > 1) & (macd > macd.ewm(span=9, adjust=False).mean())
CODES = "FGHJKMNQUVXZ"
UA = {"User-Agent": "Mozilla/5.0 (oil-signals research job)"}

# Aproximación al calendario NYMEX: festivos federales de EE. UU. + Viernes Santo
hol = USFederalHolidayCalendar().holidays("2020-01-01", "2032-12-31").union(
    pd.DatetimeIndex(GoodFriday.dates("2020-01-01", "2032-12-31")))
BDAY = CustomBusinessDay(holidays=hol)


def log(event: str, severity: str = "INFO", **kw):
    print(json.dumps({"severity": severity, "event": event, "message": kw.pop("message", event), **kw},
                     ensure_ascii=False, default=str), flush=True)


# ---------------- almacenamiento ----------------
def _blob(name):
    from google.cloud import storage
    return storage.Client().bucket(BUCKET).blob(name)


def read_text(name: str) -> str | None:
    if LOCAL:
        p = Path(LOCAL) / name
        return p.read_text(encoding="utf-8") if p.exists() else None
    b = _blob(name)
    return b.download_as_text() if b.exists() else None


def write_text(name: str, text: str, ctype: str, public_cache: str = "no-cache"):
    if LOCAL:
        Path(LOCAL).mkdir(parents=True, exist_ok=True)
        (Path(LOCAL) / name).write_text(text, encoding="utf-8")
        return
    b = _blob(name)
    b.cache_control = public_cache
    b.upload_from_string(text, content_type=ctype)


# ---------------- calendario de contratos ----------------
def last_trade(year: int, month: int) -> pd.Timestamp:
    """Último día de negociación del contrato CL de entrega year-month."""
    m = month - 1 or 12
    y = year if month > 1 else year - 1
    d25 = pd.Timestamp(y, m, 25)
    ref = d25 if BDAY.is_on_offset(d25) else d25 - BDAY
    return ref - 3 * BDAY


def contracts_from(d: pd.Timestamp, n: int = 6) -> list[dict]:
    """Contratos activos en d, excluyendo el que vence en ≤2 sesiones (ya rodado)."""
    out, y, m = [], d.year, d.month
    while len(out) < n:
        ltd = last_trade(y, m)
        if ltd >= d + 2 * BDAY:
            out.append({"ticker": f"CL{CODES[m-1]}{str(y)[2:]}.NYM", "label": f"{CODES[m-1]}{str(y)[2:]}",
                        "month": f"{y}-{m:02d}", "ltd": ltd.strftime("%Y-%m-%d")})
        m += 1
        if m > 12:
            m, y = 1, y + 1
    return out


# ---------------- datos ----------------
def download(tickers: list[str], start: str) -> dict[str, pd.DataFrame]:
    """Cierre, máximo y mínimo diarios por contrato."""
    d = yf.download(tickers, start=start, interval="1d", progress=False, auto_adjust=False, threads=True)
    out = {}
    for f in ["Close", "High", "Low"]:
        c = d[f]
        if isinstance(c, pd.Series):
            c = c.to_frame(tickers[0])
        c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
        out[f] = c
    return out


def ovx_info() -> dict:
    try:
        o = pd.read_csv(io.BytesIO(requests.get(
            "https://cdn.cboe.com/api/global/us_indices/daily_prices/OVX_History.csv", headers=UA, timeout=60).content))
        o.columns = ["d", "v"]
        o["d"] = pd.to_datetime(o["d"], format="%m/%d/%Y")
        v = o.set_index("d")["v"].dropna()
        return {"date": v.index[-1].strftime("%Y-%m-%d"), "ovx": round(float(v.iloc[-1]), 2),
                "pct": round(float((v <= v.iloc[-1]).mean() * 100), 1)}
    except Exception as e:  # noqa: BLE001
        log("SOURCE_ERROR", "WARNING", source="cboe_ovx", error=str(e))
        return {}


def stocks_info() -> dict:
    try:
        b = requests.get("https://www.eia.gov/dnav/pet/hist_xls/WCESTUS1w.xls", headers=UA, timeout=60).content
        s = pd.read_excel(io.BytesIO(b), sheet_name="Data 1", skiprows=2)
        s.columns = ["d", "v"]
        s = s.set_index(pd.to_datetime(s["d"]))["v"] / 1000
        last = s.index[-1]
        wk = last.isocalendar().week
        same = s[(s.index.year >= last.year - 5) & (s.index.year < last.year) &
                 (s.index.isocalendar().week == wk)]
        return {"date": last.strftime("%Y-%m-%d"), "stocks": round(float(s.iloc[-1]), 1),
                "chg": round(float(s.iloc[-1] - s.iloc[-2]), 2),
                "dev_pct": round(float((s.iloc[-1] / same.mean() - 1) * 100), 2)}
    except Exception as e:  # noqa: BLE001
        log("SOURCE_ERROR", "WARNING", source="eia_stocks", error=str(e))
        return {}


# ---------------- motor de señales ----------------
def new_state(d: pd.Timestamp) -> dict:
    return {"started": d.strftime("%Y-%m-%d"), "last_date": None, "held": None, "held_px": None,
            "index": 1.0, "prev_ok": None, "in_trade": False, "entry": None, "cooldown": 0, "trades": []}


def _px(frame: pd.DataFrame, d, t) -> float:
    return float(frame.at[d, t]) if t in frame and d in frame.index and np.isfinite(frame.at[d, t]) else np.nan


def step(st: dict, d: pd.Timestamp, px: dict[str, pd.DataFrame]) -> list[dict]:
    """Procesa la sesión d. Devuelve eventos (entrada/salida).

    Salidas solo en +TP / −SL (órdenes límite y stop en esos niveles): se detectan con el máximo y
    el mínimo del día del contrato mantenido. Si un mismo día toca ambos, se asume el stop (conservador).
    """
    events = []
    closes = px["Close"]
    cons = contracts_from(d)
    c1, c4 = cons[0]["ticker"], cons[3]["ticker"]
    p1, p4 = closes.at[d, c1] if c1 in closes else np.nan, closes.at[d, c4] if c4 in closes else np.nan
    if not (np.isfinite(p1) and np.isfinite(p4)):
        log("MISSING_PRICES", "WARNING", date=d.strftime("%Y-%m-%d"), c1=c1, c4=c4)
        return events
    carry = float(np.log(p1 / p4) * 4)

    # 1) rentabilidad del día sobre el contrato mantenido (índice continuo con roll)
    idx_prev = st["index"]
    held, hp = st["held"], st["held_px"]
    h_close, h_high, h_low = (_px(px["Close"], d, held), _px(px["High"], d, held), _px(px["Low"], d, held)) if held else (np.nan,) * 3
    if held and hp and np.isfinite(h_close):
        st["index"] = idx_prev * h_close / hp
    # 2) regla (la condición de entrada usa el carry del día anterior)
    ok = bool(st["prev_ok"]) if st["prev_ok"] is not None else False
    ds = d.strftime("%Y-%m-%d")
    if st["in_trade"]:
        e = st["entry"]
        armed = bool(e.get("armed"))  # el stop ya se subió a +BE_STOP en una sesión anterior
        stop = BE_STOP if armed else -SL
        tp_idx, sl_idx = e["index"] * (1 + TP), e["index"] * (1 + stop)
        hi_idx = idx_prev * (h_high / hp) if hp and np.isfinite(h_high) else st["index"]
        lo_idx = idx_prev * (h_low / hp) if hp and np.isfinite(h_low) else st["index"]
        lvl = stop if lo_idx <= sl_idx else TP if hi_idx >= tp_idx else None
        days = int(len(pd.bdate_range(e["date"], ds, freq=BDAY)) - 1)
        if lvl is None and not armed and hi_idx >= e["index"] * (1 + BE_TRIGGER):
            e["armed"] = True  # tocó +10 %: desde la próxima sesión el stop está en +1,5 %
            events.append({"type": "STOP_PROTEGIDO", "date": ds, "stop_px": round(e["px"] * (1 + BE_STOP), 2)})
        if lvl is not None:
            # precio de salida en el contrato mantenido equivalente al nivel
            exit_px = e["px"] * (1 + lvl)  # precio WTI del nivel ejecutado
            tr = {"entry": e["date"], "exit": ds, "entry_px": e["px"], "exit_px": round(float(exit_px), 2),
                  "ret": round(lvl * 100, 2), "days": days,
                  "reason": "objetivo" if lvl == TP else "stop protegido" if armed else "stop"}
            st["trades"].append(tr)
            st["index"] = e["index"] * (1 + lvl)  # la operación se cierra exactamente en el nivel
            st["in_trade"], st["entry"], st["cooldown"] = False, None, COOLDOWN
            events.append({"type": "SALIDA", **tr})
        elif not ok:  # la curva pasó a contango: se vende al cierre
            r = st["index"] / e["index"] - 1
            tr = {"entry": e["date"], "exit": ds, "entry_px": e["px"], "exit_px": round(float(h_close), 2),
                  "ret": round(r * 100, 2), "days": days, "reason": "contango"}
            st["trades"].append(tr)
            st["in_trade"], st["entry"] = False, None
            events.append({"type": "SALIDA", **tr})
    else:
        st["cooldown"] = max(st["cooldown"] - 1, 0)
        flt = bool(px["filter_prev"].get(d, False)) if "filter_prev" in px else False  # momento 3m + MACD de ayer
        if ok and flt and st["cooldown"] == 0 and st["last_date"] is not None:
            st["in_trade"] = True
            st["entry"] = {"date": ds, "index": st["index"], "px": round(float(p1), 2), "contract": cons[0]["label"]}
            events.append({"type": "ENTRADA", "date": ds, "px": round(float(p1), 2), "carry": round(carry * 100, 2),
                           "tp_px": round(float(p1) * (1 + TP), 2), "sl_px": round(float(p1) * (1 - SL), 2)})
    # 3) roll: se mantiene siempre el primer contrato activo (índice continuo, como el backtest)
    st["held"] = c1
    st["held_px"] = float(p1)
    st["prev_ok"] = carry > 0
    st["last_date"] = ds
    st["last_carry"] = round(carry * 100, 2)
    st["curve"] = [{"label": c["label"], "month": c["month"], "ltd": c["ltd"],
                    "px": round(float(closes.at[d, c["ticker"]]), 2) if c["ticker"] in closes and
                    np.isfinite(closes.at[d, c["ticker"]]) else None} for c in cons]
    return events


def main():
    today = pd.Timestamp(dt.datetime.now(dt.timezone(dt.timedelta(hours=-5))).date())
    raw = read_text("state.json")
    st = json.loads(raw) if raw else new_state(today)
    hist_raw = read_text("history.csv")
    hist = pd.read_csv(io.StringIO(hist_raw)) if hist_raw else pd.DataFrame(
        columns=["date", "c1", "c1_px", "c4_px", "carry", "index", "in_trade", "signal"])

    start = (pd.Timestamp(st["last_date"]) - pd.Timedelta(days=10)) if st["last_date"] else today - pd.Timedelta(days=15)
    tickers = sorted({c["ticker"] for d in pd.bdate_range(start, today, freq=BDAY) for c in contracts_from(d)})
    px = download(tickers, start.strftime("%Y-%m-%d"))
    # Filtro de momento sobre el WTI cercano (CL=F); se necesita ~1 año de historia
    try:
        wti = download(["CL=F"], (start - pd.Timedelta(days=400)).strftime("%Y-%m-%d"))["Close"]["CL=F"].dropna()
        wti = wti[wti > 0]
        filt = momentum_filter(wti)
        px["filter_prev"] = filt.shift(1).fillna(False).to_dict()
        st["filter_now"] = {"ok": bool(filt.iloc[-1]), "mom3": round(float((wti.iloc[-1] / wti.iloc[-64] - 1) * 100), 2),
                            "macd_up": bool((lambda m: m.iloc[-1] > m.ewm(span=9, adjust=False).mean().iloc[-1])(
                                wti.ewm(span=12, adjust=False).mean() - wti.ewm(span=26, adjust=False).mean())),
                            "date": wti.index[-1].strftime("%Y-%m-%d")}
    except Exception as e:  # noqa: BLE001
        log("SOURCE_ERROR", "ERROR", source="yahoo_cl_filter", error=str(e))
    closes = px["Close"]
    sessions = [d for d in closes.dropna(how="all").index if d <= today]
    if st["last_date"]:
        sessions = [d for d in sessions if d > pd.Timestamp(st["last_date"])]
    else:
        sessions = sessions[-2:]  # primera ejecución: un día para fijar el carry previo y el actual
    log("RUN_START", sessions=[d.strftime("%Y-%m-%d") for d in sessions], tickers=tickers)

    all_events = []
    for d in sessions:
        ev = step(st, d, px)
        all_events += ev
        cons = st.get("curve", [])
        hist.loc[len(hist)] = [st["last_date"], cons[0]["label"] if cons else "", cons[0]["px"] if cons else None,
                               cons[3]["px"] if len(cons) > 3 else None, st.get("last_carry"),
                               round(st["index"], 6), st["in_trade"],
                               "COMPRA" if st["in_trade"] else "FUERA"]
        for e in ev:
            log("SIGNAL_CHANGE", "NOTICE", signal=e["type"], date=e.get("date", e.get("exit")),
                message=(f"CL: ENTRADA largo a {e['px']} $ (objetivo {e['tp_px']}, stop {e['sl_px']}, carry {e['carry']} %)"
                         if e["type"] == "ENTRADA" else
                         f"CL: SALIDA por {e['reason']} a {e['exit_px']} $ ({e['ret']:+.2f} % en {e['days']} sesiones)"),
                detail=e)
    hist = hist.drop_duplicates("date", keep="last")

    # Estado actual para el dashboard
    cur = {"date": st["last_date"], "carry": st.get("last_carry"), "curve": st.get("curve", []),
           "in_trade": st["in_trade"], "cooldown": st["cooldown"], "started": st["started"], "filter": st.get("filter_now")}
    if st["in_trade"]:
        e = st["entry"]
        cur.update({"signal": "COMPRA" if e["date"] == st["last_date"] else "MANTENER",
                    "entry": e, "pnl": round((st["index"] / e["index"] - 1) * 100, 2),
                    "tp_px": round(e["px"] * (1 + TP), 2),
                    "sl_px": round(e["px"] * (1 + (BE_STOP if e.get("armed") else -SL)), 2), "armed": bool(e.get("armed"))})
    else:
        just_exit = st["trades"] and st["trades"][-1]["exit"] == st["last_date"]
        cur["signal"] = ({"objetivo": "OBJETIVO", "stop": "STOP", "contango": "CONTANGO"}[st["trades"][-1]["reason"]]
                         if just_exit else "FUERA")
        cur["why"] = ("espera tras objetivo/stop" if st["cooldown"] > 0 else
                      "curva en contango (carry ≤ 0)" if not st.get("prev_ok") else
                      "sin confirmación de momento (3 meses o MACD)" if not (st.get("filter_now") or {}).get("ok") else
                      "pendiente de entrada")
    # Precio continuo CL=F desde el final de los datos de la EIA, para enlazar el gráfico con el periodo en vivo
    live_price = {"x": [], "y": []}
    try:
        lp = download(["CL=F"], "2024-04-06")["Close"]["CL=F"].dropna()
        lp = lp[lp > 0]
        live_price = {"x": [d.strftime("%Y-%m-%d") for d in lp.index], "y": [round(float(v), 2) for v in lp]}
    except Exception as e:  # noqa: BLE001
        log("SOURCE_ERROR", "WARNING", source="yahoo_cl_front", error=str(e))
    payload = {"live_price": live_price,
               "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
               "current": cur, "trades": st["trades"][::-1][:50], "events_today": all_events,
               "history": hist.tail(800).to_dict(orient="list"),
               "ovx": ovx_info(), "stocks": stocks_info(),
               "backtest": json.loads((HERE / "backtest.json").read_text(encoding="utf-8")),
               "recon": (json.loads((HERE / "recon.json").read_text(encoding="utf-8"))
                         if (HERE / "recon.json").exists() else {"trades": []}),
               "rule": {"filter": "momento 3 meses > 0 y MACD > señal", "tp": TP * 100, "sl": SL * 100, "be_trigger": BE_TRIGGER * 100, "be_stop": BE_STOP * 100, "cooldown": COOLDOWN}}

    blob = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str).replace("</", "<\\/")
    html = (HERE / "template.html").read_text(encoding="utf-8").replace("/*DATA*/null", blob)
    write_text("index.html", html, "text/html; charset=utf-8", "public, max-age=300")
    write_text("latest.json", json.dumps(payload["current"], ensure_ascii=False, default=str), "application/json")
    write_text("history.csv", hist.to_csv(index=False), "text/csv")
    write_text("state.json", json.dumps(st, ensure_ascii=False, default=str), "application/json")
    build_indicators()
    log("RUN_OK", signal=cur["signal"], date=cur["date"], carry=cur["carry"], events=len(all_events))


def build_indicators():
    """Segunda página: indicadores del petróleo (OVX, inventarios, tipos…) con los scripts de oil-lab."""
    import subprocess
    lab = HERE / "indicadores"
    if not lab.exists():
        log("INDICATORS_SKIPPED", "WARNING", message="carpeta indicadores no incluida en la imagen")
        return
    try:
        for script in ["fetch_data.py", "analyze.py", "build.py"]:
            r = subprocess.run([sys.executable, "-W", "ignore", script], cwd=lab, capture_output=True, text=True, timeout=600)
            if r.returncode != 0:
                raise RuntimeError(f"{script}: {r.stderr[-800:]}")
        write_text("indicadores.html", (lab / "index.html").read_text(encoding="utf-8"),
                   "text/html; charset=utf-8", "public, max-age=300")
        log("INDICATORS_OK")
    except Exception as e:  # noqa: BLE001
        log("INDICATORS_FAILED", "ERROR", error=str(e))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        log("RUN_FAILED", "ERROR", error=repr(e))
        sys.exit(1)
