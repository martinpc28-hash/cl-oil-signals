"""Descarga datos gratuitos para analizar el petróleo y guarda copia local fechada.

Fuentes (sin clave API):
  - Cboe: OVX (volatilidad implícita del petróleo) y VIX
  - EIA: precio spot WTI diario e inventarios semanales de crudo (vía FRED, mismo dato EIA)
  - Tesoro EE. UU.: curva de tipos nominal diaria
"""
import datetime as dt
import io
import sys
from pathlib import Path

import pandas as pd
import requests

BASE = Path(__file__).parent
RAW = BASE / "data" / "raw" / dt.date.today().isoformat()
RAW.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "Mozilla/5.0 (oil-lab research script)"}

SOURCES = {
    "ovx": "https://cdn.cboe.com/api/global/us_indices/daily_prices/OVX_History.csv",
    "vix": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv",
    "wti": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO",
}
# EIA directo (XLS, requiere `pip install xlrd`)
EIA_STOCKS = "https://www.eia.gov/dnav/pet/hist_xls/WCESTUS1w.xls"


def get(url: str) -> bytes:
    r = requests.get(url, headers=UA, timeout=60)
    r.raise_for_status()
    return r.content


def treasury(years):
    frames = []
    for y in years:
        url = (
            "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            f"daily-treasury-rates.csv/{y}/all?type=daily_treasury_yield_curve"
            f"&field_tdr_date_value={y}&page&_format=csv"
        )
        try:
            frames.append(pd.read_csv(io.BytesIO(get(url))))
        except Exception as e:  # noqa: BLE001
            print(f"  tesoro {y}: {e}", file=sys.stderr)
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(RAW / "treasury.csv", index=False)
    return df


def main():
    for name, url in SOURCES.items():
        try:
            content = get(url)
            (RAW / f"{name}.csv").write_bytes(content)
            print(f"OK  {name:13s} {len(content)/1024:8.1f} KB")
        except Exception as e:  # noqa: BLE001
            print(f"ERR {name:13s} {e}")
    if not (RAW / "wti.csv").exists():
        # FRED a veces no responde: mismo dato directamente de la EIA (hoja Data 1, fila de cabecera 3)
        try:
            x = pd.read_excel(io.BytesIO(get("https://www.eia.gov/dnav/pet/hist_xls/RWTCd.xls")), sheet_name="Data 1", skiprows=2)
            x.columns = ["observation_date", "DCOILWTICO"]
            x["observation_date"] = pd.to_datetime(x["observation_date"]).dt.strftime("%Y-%m-%d")
            x.dropna().to_csv(RAW / "wti.csv", index=False)
            print(f"OK  wti (EIA, reserva) {len(x)} filas")
        except Exception as e:  # noqa: BLE001
            print(f"ERR wti (EIA, reserva) {e}")
    try:
        content = get(EIA_STOCKS)
        (RAW / "crude_stocks.xls").write_bytes(content)
        print(f"OK  crude_stocks  {len(content)/1024:8.1f} KB")
    except Exception as e:  # noqa: BLE001
        print(f"ERR crude_stocks  {e}")
    # Futuro WTI mes cercano (Yahoo, sin API oficial): rellena los días que la EIA aún no ha publicado
    try:
        import yfinance as yf
        cl = yf.download("CL=F", period="3mo", interval="1d", progress=False, auto_adjust=False)
        if cl.empty:
            raise RuntimeError("respuesta vacía")
        close = cl["Close"].squeeze().dropna()
        close.rename("cl").to_frame().rename_axis("date").to_csv(RAW / "cl_front.csv")
        print(f"OK  cl_front      {len(close)} filas, último {close.index[-1].date()}")
    except Exception as e:  # noqa: BLE001
        print(f"ERR cl_front      {e} (se usará solo la EIA)")
    this_year = dt.date.today().year
    df = treasury(range(this_year - 9, this_year + 1))
    print(f"OK  treasury      {len(df)} filas")
    print(f"Guardado en {RAW}")


if __name__ == "__main__":
    main()
