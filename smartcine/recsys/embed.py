"""Sentence-embedding encoder, no PyTorch needed. Two backends:
- BAAI/bge-small-en-v1.5 via ONNX/fastembed (default; ~65 MB, best quality, needs ~1 GB RAM)
- Model2Vec static models such as minishlab/potion-base-8M (any "minishlab/" name; ~30 MB,
  ~120 MB RAM, ~100x cheaper per document - used on small free hosts)
Models download once into the cache folder; they are never stored in the repo."""
import logging
import os
import threading

import numpy as np

log = logging.getLogger(__name__)
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    _lock = threading.Lock()

    def __init__(self, model_name, cache_dir):
        self.model_name = model_name
        self.cache_dir = str(cache_dir)
        self._model = None
        # SMARTCINE_SEMANTIC=0 turns the embedding model off (small free hosts with 512 MB RAM);
        # the plot TF-IDF, lexical, CF and TMDB channels still run.
        self.available = os.getenv("SMARTCINE_SEMANTIC", "1").strip().lower() not in ("0", "false", "no", "off")
        self.static = model_name.startswith("minishlab/")
        self.dim = 256 if self.static else 384

    def _load(self):
        if self._model is None and self.available:
            with self._lock:
                if self._model is None:
                    try:
                        if self.static:
                            from model2vec import StaticModel
                            os.environ.setdefault("HF_HOME", self.cache_dir)
                            self._model = StaticModel.from_pretrained(self.model_name, force_download=False)
                            self.dim = int(self._model.dim)
                        else:
                            from fastembed import TextEmbedding
                            self._model = TextEmbedding(self.model_name, cache_dir=self.cache_dir,
                                                        threads=os.cpu_count(), max_length=192)
                    except Exception as e:  # noqa: BLE001
                        log.warning("Sentence embedder unavailable (%s); semantic channel disabled", e)
                        self.available = False
        return self._model

    def encode(self, texts, query=False, batch_size=64):
        m = self._load()
        if m is None:
            return None
        with self._lock:
            if self.static:
                vecs = np.asarray(m.encode(list(texts), batch_size=batch_size), dtype=np.float32)
            else:
                if query:
                    texts = [QUERY_PREFIX + t for t in texts]
                vecs = np.array(list(m.embed(list(texts), batch_size=batch_size)), dtype=np.float32)
        return vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
