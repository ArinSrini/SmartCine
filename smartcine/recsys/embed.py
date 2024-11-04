"""Sentence-embedding encoder (BAAI/bge-small-en-v1.5 via ONNX/fastembed, no PyTorch).
The model (~65 MB) downloads once into ~/.cache/smartcine - it is never stored in the repo."""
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
        self.available = True
        self.dim = 384

    def _load(self):
        if self._model is None and self.available:
            with self._lock:
                if self._model is None:
                    try:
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
        if query:
            texts = [QUERY_PREFIX + t for t in texts]
        with self._lock:
            vecs = np.array(list(m.embed(list(texts), batch_size=batch_size)), dtype=np.float32)
        return vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9)
