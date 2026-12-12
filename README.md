# Señales de compra y venta en CL (WTI) con datos gratuitos

Investigación y despliegue en Google Cloud de un sistema de señales para el futuro de petróleo WTI (CL), construido solo con fuentes gratuitas y sin claves API: Cboe, EIA, Departamento del Tesoro de EE. UU. y Yahoo Finance.

**Dashboard en vivo:** [señales CL](https://storage.googleapis.com/market-ml-lab-51c3-oil-signals/index.html) · [indicadores del petróleo](https://storage.googleapis.com/market-ml-lab-51c3-oil-signals/indicadores.html)

> Proyecto experimental y educativo. Genera señales, no ejecuta operaciones y no es asesoramiento financiero.

## La regla

| | |
|---|---|
| Condición de compra | Curva en **backwardation**: carry = ln(C1/C4) × 4 > 0 al cierre anterior |
| Entrada | Al cierre, largo en el contrato cercano (se rueda 2 sesiones antes del vencimiento) |
| Salida | **Solo** en +10 % (objetivo) o −10 % (stop): cada operación termina en +10 % o −10 % |
| Reentrada | Tras cada salida se esperan 21 sesiones |

## Cómo se eligió (sin mirar el resultado)

1. **Indicadores sobre el spot** ([analyze.py](analyze.py), [signals.py](signals.py)): el OVX anticipa la volatilidad mejor que la volatilidad pasada (correlación 0,72 frente a 0,59), pero ni la tendencia ni las sorpresas de inventarios dieron una ventaja estable.
2. **Curva de futuros** ([research_curve.py](research_curve.py)): contratos 1–4 de NYMEX publicados por la EIA (1986–abril de 2024), con una serie de retornos negociable que tiene en cuenta el roll. Las 9 reglas candidatas se fijaron antes de ver resultados; se eligió con **1986–2005** y se evaluó con **2006–2024** sin reajustar.

| Regla | Sharpe 1986–2005 | Sharpe 2006–2024 |
|---|---|---|
| Carry solo largo (salir al pasar a contango) | 0,65 | 0,23 |
| Tendencia 200 días | 0,54 | −0,01 |
| Momentum 12 meses | 0,25 | −0,03 |
| Comprar y mantener el futuro | 0,43 | −0,06 |
| **Carry solo largo con salidas solo en ±10 % (desplegada)** | **0,48** | **0,18** |

Con la regla desplegada, el periodo 2006–2024 tiene 41 operaciones, un 59 % ganadoras y una peor caída del −31 %. La ventaja es modesta.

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
