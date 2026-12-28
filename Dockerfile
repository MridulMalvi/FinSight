FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
WORKDIR /app
COPY requirements-v2.txt .
RUN pip install --no-cache-dir -r requirements-v2.txt && useradd --uid 10001 --create-home finsight
COPY api api
COPY database database
COPY ingestion ingestion
COPY ml ml
COPY news news
COPY pipelines pipelines
COPY evaluation/datasets evaluation/datasets
COPY evaluation/demo/benchmark.json evaluation/demo/portable.json evaluation/demo/
USER finsight
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','8000')+'/health', timeout=4)"
CMD ["sh", "-c", "exec uvicorn api.v2:app --host 0.0.0.0 --port ${PORT:-8000}"]
