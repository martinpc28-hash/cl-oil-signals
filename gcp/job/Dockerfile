FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY main.py template.html backtest.json recon.json ./
COPY indicadores/ ./indicadores/
CMD ["python", "main.py"]
