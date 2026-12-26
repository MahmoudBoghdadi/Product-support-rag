FROM python:3.12-slim AS build
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --prefix=/install .

FROM python:3.12-slim
RUN useradd --create-home app && mkdir /data && chown app /data
COPY --from=build /install /usr/local
COPY --chown=app models /models
USER app
ENV DATA_DIR=/data RERANKER_DIR=/models/reranker
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=60s CMD \
    python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health/live')"
CMD ["uvicorn", "support_rag.service:app", "--host", "0.0.0.0", "--port", "8000"]
