# SmartCine image for Hugging Face Spaces (Docker SDK) or any container host.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SMARTCINE_EMBED_CACHE=/home/user/.cache/smartcine \
    HF_HOME=/home/user/.cache/huggingface \
    PORT=7860

# Spaces run containers as uid 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install -r requirements.txt gunicorn

COPY --chown=user . .
USER user

# Bake the 65 MB sentence-embedding model into the image so cold starts are fast.
RUN python -c "from smartcine.config import Config; from smartcine.recsys.embed import Embedder; \
Embedder(Config.EMBED_MODEL, Config.EMBED_CACHE).encode(['warm up'])"

EXPOSE 7860
# One worker (the catalogue index lives in memory), many threads for concurrent chats.
CMD ["sh", "-c", "gunicorn -w 1 --threads 8 --timeout 180 -b 0.0.0.0:${PORT} app:app"]
