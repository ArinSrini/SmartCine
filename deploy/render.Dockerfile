# SmartCine image for Render's free web service (512 MB RAM, 0.1 CPU, no card required).
# Same app and the same AI pipeline; the sentence embeddings come from Model2Vec
# (minishlab/potion-base-8M, a static model distilled from a bge encoder) instead of the ONNX
# bge-small model, with its own CB2CF bridge (models/bridge_potion-base-8M.npz).
# About 120 MB smaller in RAM and ~100x cheaper per document, so it fits the free instance.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    SMARTCINE_EMBED_MODEL=minishlab/potion-base-8M \
    SMARTCINE_EMBED_CACHE=/home/user/.cache/smartcine \
    HF_HOME=/home/user/.cache/smartcine \
    SMARTCINE_AUTO_REFRESH=0 \
    MALLOC_ARENA_MAX=2 \
    PORT=10000

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN grep -v -i -E "^(fastembed|pytest)" requirements.txt > requirements-render.txt \
 && pip install -r requirements-render.txt gunicorn

COPY --chown=user . .
RUN mkdir -p instance && chown -R user:user /home/user/app
USER user

# Bake the 30 MB embedding model into the image so waking up does not download it.
RUN python -c "from smartcine.config import Config; from smartcine.recsys.embed import Embedder; \
Embedder(Config.EMBED_MODEL, Config.EMBED_CACHE).encode(['warm up'])"

EXPOSE 10000
# One worker (the catalogue index lives in memory); a few threads are plenty on 0.1 CPU.
CMD ["sh", "-c", "gunicorn -w 1 --threads 4 --timeout 300 -b 0.0.0.0:${PORT} app:app"]
