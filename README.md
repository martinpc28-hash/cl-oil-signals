# Señales de compra y venta en CL (WTI) con datos gratuitos

Investigación y despliegue en Google Cloud de un sistema de señales para el futuro de petróleo WTI (CL), construido solo con fuentes gratuitas y sin claves API: Cboe, EIA, Departamento del Tesoro de EE. UU. y Yahoo Finance.

**Dashboard en vivo:** [señales CL](https://storage.googleapis.com/market-ml-lab-51c3-oil-signals/index.html) · [indicadores del petróleo](https://storage.googleapis.com/market-ml-lab-51c3-oil-signals/indicadores.html)

> Proyecto experimental y educativo. Genera señales, no ejecuta operaciones y no es asesoramiento financiero.

## La regla

| | |
|---|---|
| Condición de compra | Curva en **backwardation** (carry = ln(C1/C4) × 4 > 0), **WTI más alto que hace 3 meses** y **MACD(12,26) por encima de su señal(9)**, todo al cierre anterior |
| Entrada | Al cierre, largo en el contrato cercano (se rueda 2 sesiones antes del vencimiento) |
| Salida | +15 % (objetivo), −7,5 % (stop; sube a +1,5 % cuando la operación toca +10 %) o al cierre del día en que la curva pasa a contango |
| Reentrada | Tras un objetivo o un stop se esperan 21 sesiones |

## Cómo se eligió (sin mirar el resultado)

1. **Indicadores sobre el spot** ([analyze.py](analyze.py), [signals.py](signals.py)): el OVX anticipa la volatilidad mejor que la volatilidad pasada (correlación 0,72 frente a 0,59), pero ni la tendencia ni las sorpresas de inventarios dieron una ventaja estable.
2. **Curva de futuros** ([research_curve.py](research_curve.py)): contratos 1–4 de NYMEX publicados por la EIA (1986–abril de 2024), con una serie de retornos negociable que tiene en cuenta el roll. Las 9 reglas candidatas se fijaron antes de ver resultados; se eligió con **1986–2005** y se evaluó con **2006–2024** sin reajustar.

| Regla | Sharpe 1986–2005 | Sharpe 2006–2024 |
|---|---|---|
| Carry solo largo (salir al pasar a contango) | 0,65 | 0,23 |
| Tendencia 200 días | 0,54 | −0,01 |
| Momentum 12 meses | 0,25 | −0,03 |
| Comprar y mantener el futuro | 0,43 | −0,06 |
| Carry solo largo con salidas solo en ±10 % | 0,48 | 0,18 |
| Carry: objetivo +15 %, stop −7,5 %, salida en contango (futuro) | 0,59 | 0,63 |

3. **Objetivo y stop** ([research_tpsl.py](research_tpsl.py)): rejilla de 70 combinaciones. Salir también al pasar a contango sube la mediana del Sharpe fuera de muestra de 0,05 a 0,33. La combinación +15 % / −7,5 % está en el centro de la zona estable (TP 10–15 %, SL 5–7,5 %). Ojo: saber que esa zona es la mejor después de 2005 requiere mirar el resultado; la elección estrictamente previa (TP 20 %, sin stop) dio 0,38.
4. **Búsqueda de Sharpe 1 sobre el spot** ([research_spot.py](research_spot.py)): 36 estrategias de momentum, medias, rupturas y reversión, con y sin objetivo de volatilidad. Ninguna supera 0,31 fuera de muestra; el walk-forward anual da 0,01. Sin la curva, el precio del WTI casi no tiene señal aprovechable.
5. **Hueco 2024–2026** ([reconstruct_gap.py](reconstruct_gap.py)): sin curva completa, se reconstruye con el WTI spot y la pendiente entre CL=F y un contrato diferido; el registro en vivo continúa esa historia.

Todo se mide en precio WTI spot (EIA). Con el filtro de momento 3 meses + MACD (elegido entre 27 filtros con 1987–2005), la regla desplegada da Sharpe 0,46 en 1987–2005 y 0,73 en 2006–2024 (+8,7 %/año, peor caída −22 %; 0,64 medido con máximo y mínimo diario). Ningún filtro ni combinación de objetivo/stop llega a Sharpe 1; lo realista hacia adelante es 0,4–0,6.

**Límites:** costes de 5 pb por operación; el backtest solo tiene cierres y da un nivel por tocado cuando el cierre lo cruza (en vivo se usan el máximo y el mínimo del día); no se modelan huecos de precio; el 20 de abril de 2020, con precio negativo, queda fuera.

## Arquitectura en GCP

```
Cloud Scheduler (L–V 18:30 Nueva York)
   └─▶ Cloud Run Job "oil-signals"  (gcp/job/main.py)
          ├─ Yahoo Finance: contratos CL individuales (cierre, máximo, mínimo)
          ├─ Cboe OVX · EIA inventarios · Tesoro (página de indicadores)
          ├─ estado de la operación ─▶ Cloud Storage (state.json, history.csv)
          ├─ dashboards ─▶ Cloud Storage público (index.html, indicadores.html)
          └─ log SIGNAL_CHANGE ─▶ Cloud Monitoring ─▶ email
```

## Uso

```powershell
pip install pandas numpy requests yfinance xlrd
python fetch_data.py         # descarga y guarda una copia fechada en data/raw/
python analyze.py            # indicadores
python build.py              # genera index.html
python research_curve.py     # backtest de la curva (necesita cl1..cl4.xls de la EIA en data/raw/<fecha>/)
```

Para desplegar (desde esta carpeta, con gcloud autenticado):

```powershell
.\gcp\deploy.ps1 -Project <proyecto-gcp> -AlertEmail <tu-email>
```

## Fuentes

- [Cboe](https://www.cboe.com/tradable_products/vix/vix_historical_data/): OVX
- [EIA](https://www.eia.gov/petroleum/data.php): precio spot WTI, inventarios semanales y futuros NYMEX 1–4 (históricos)
- [Tesoro de EE. UU.](https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics): curva de tipos
- [Yahoo Finance](https://finance.yahoo.com/) (vía `yfinance`, sin API oficial): contratos CL activos
