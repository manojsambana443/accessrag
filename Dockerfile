FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding and reranker models into the image, so pods start without
# downloading from Hugging Face and work in clusters with no internet egress.
RUN python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/models'); TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2', cache_dir='/models')"
ENV FASTEMBED_CACHE_PATH=/models

COPY src ./src
COPY migrations ./migrations

RUN useradd --uid 10001 --no-create-home app && chown -R 10001 /models
USER 10001
EXPOSE 8000 9100
CMD ["uvicorn", "accessrag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
