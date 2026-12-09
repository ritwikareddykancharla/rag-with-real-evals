FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml README.md LICENSE ./
COPY src/ src/
COPY bench/ bench/
COPY doc/ doc/
COPY ui/ ui/

RUN uv sync --no-dev

ENV RAG_DB_PATH=/data/rag_evals.sqlite3
ENV RAG_PRELOAD_CORPUS=1
ENV RAG_EMBEDDER=fastembed
ENV RAG_RERANKER=cross-encoder

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "rag_evals.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
