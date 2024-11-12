"""Runtime wrappers around the pre-trained collaborative artefacts and the live catalogue index."""
import logging
import threading
import time

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..text import lexical_soup, semantic_doc
from .features import content_features

log = logging.getLogger(__name__)


class CFModel:
    """EASE^R (sparsified) + PureSVD item factors + CB2CF bridge, trained on MovieLens-25M."""

    def __init__(self, path):
        self.ok = path.exists()
        if not self.ok:
            log.warning("CF artefacts missing at %s - collaborative channels disabled", path)
            return
        z = np.load(path)
        self.tmdb_ids = z["tmdb_ids"].astype(np.int64)
        self.index = {int(t): n for n, t in enumerate(self.tmdb_ids)}
        self.ease_idx = z["ease_idx"].astype(np.int64)
        self.ease_val = z["ease_val"].astype(np.float32)
        self.Q = z["svd_q"].astype(np.float32)
        self.pop = z["pop"].astype(np.float64)
        self.W, self.mu, self.b = z["bridge_w"], z["bridge_mu"], z["bridge_b"]
        self.n = len(self.tmdb_ids)

    def known(self, tmdb_id):
        return self.ok and int(tmdb_id) in self.index

    def history(self, weighted):
        """weighted: {tmdb_id: weight} -> (idx array, weights array) for CF-known items."""
        if not self.ok:
            return np.array([], int), np.array([])
        pairs = [(self.index[int(t)], w) for t, w in weighted.items() if int(t) in self.index]
        if not pairs:
            return np.array([], int), np.array([])
        idx, w = zip(*pairs)
        return np.array(idx), np.array(w, np.float32)

    def ease(self, hidx, hw):
        s = np.zeros(self.n, np.float32)
        for i, w in zip(hidx, hw):
            np.add.at(s, self.ease_idx[i], w * self.ease_val[i])
        return s

    def ease_contributors(self, hidx, hw, target):
        """Exact additive attribution of an EASE score to the user's history items."""
        out = []
        for i, w in zip(hidx, hw):
            row = self.ease_idx[i]
            hit = np.where(row == target)[0]
            if len(hit):
                out.append((int(self.tmdb_ids[i]), float(w * self.ease_val[i][hit[0]])))
        return sorted(out, key=lambda x: -x[1])

    def user_factor(self, hidx, hw):
        return (self.Q[hidx] * hw[:, None]).sum(0) if len(hidx) else None

    def bridge(self, F):
        return (np.asarray(F, np.float32) - self.mu) @ self.W + self.b


class CatalogIndex:
    """In-memory view of the SQLite catalogue: embeddings + TF-IDF over the word soup.
    Grows as movies are pulled from TMDB; rebuilt incrementally (debounced)."""

    def __init__(self, store, embedder, model_name):
        self.store = store
        self.embedder = embedder
        self.model_name = model_name
        self.lock = threading.RLock()
        self.ids, self.pos, self.E, self.recs = [], {}, np.zeros((0, 384), np.float32), {}
        self.F = None
        self.emb_detailed = set()
        self._queue, self._worker = {}, None
        self._tfidf = None
        self._tfidf_built = None
        self._plot, self._plot_built = None, None
        self._tfidf_ids = None
        self._dirty_tfidf = True
        self.load()

    def load(self):
        ids, E = self.store.get_embeddings(self.model_name)
        with self.lock:
            self.ids = list(ids)
            self.pos = {m: n for n, m in enumerate(self.ids)}
            self.E = E if len(ids) else np.zeros((0, 384), np.float32)
            self.recs = self.store.get_movies(self.ids)
            self.emb_detailed = {m for m, r in self.recs.items() if r.get("detailed")}
            self._dirty_tfidf = True
            self.F = None

    def ensure(self, recs, inline=32):
        """Store + embed records (new ones, or ones that just gained credits/keywords).
        At most `inline` new movies are embedded synchronously; the rest (and re-embeds of
        records that gained credits/keywords) are queued for the background worker."""
        recs = [r for r in recs if r and r.get("id")]
        if not recs:
            return
        old = self.store.get_movies([r["id"] for r in recs])
        merged = []
        for r in recs:
            o = old.get(r["id"])
            if o and o.get("detailed") and not r.get("detailed"):
                o.update({k: r[k] for k in ("popularity", "vote_average", "vote_count") if r.get(k)})
                merged.append(o)
            else:
                merged.append(r)
        self.store.upsert_movies(merged)
        with self.lock:
            todo = [r for r in merged if r["id"] not in self.pos
                    or (r.get("detailed") and r["id"] not in self.emb_detailed)]
            for r in merged:
                self.recs[r["id"]] = r
            self._dirty_tfidf = True
            self.F = None
        if not todo or not self.embedder.available:
            return
        new = [r for r in todo if r["id"] not in self.pos]
        now, later = new[:inline], [r for r in todo if r not in new[:inline]]
        if later:
            self._enqueue(later)
        if now:
            self._embed(now)

    def _enqueue(self, recs):
        with self.lock:
            for r in recs:
                self._queue[r["id"]] = r
            if self._queue and (self._worker is None or not self._worker.is_alive()):
                self._worker = threading.Thread(target=self._drain, daemon=True)
                self._worker.start()

    def wait(self):
        """Block until the background embedding queue is empty (used by the CLI sync)."""
        while True:
            with self.lock:
                w = self._worker
                pending = len(self._queue)
            if w is None or not w.is_alive():
                if pending:
                    self._enqueue([])
                    continue
                return
            w.join(timeout=5)
            log.info("embedding queue: %d movies left", pending)

    def _drain(self):
        while True:
            with self.lock:
                batch = list(self._queue.values())[:16]
                for r in batch:
                    self._queue.pop(r["id"], None)
            if not batch:
                return
            try:
                self._embed(batch)
            except Exception as e:  # noqa: BLE001
                log.warning("background embedding failed: %s", e)

    def _embed(self, todo):
        vecs = self.embedder.encode([semantic_doc(r) for r in todo])
        if vecs is None:
            return
        self.store.put_embeddings(self.model_name, [r["id"] for r in todo], vecs)
        with self.lock:
            add_ids, add_vecs = [], []
            for r, v in zip(todo, vecs):
                if r.get("detailed"):
                    self.emb_detailed.add(r["id"])
                if r["id"] in self.pos:
                    self.E[self.pos[r["id"]]] = v
                else:
                    add_ids.append(r["id"])
                    add_vecs.append(v)
            if add_ids:
                self.pos.update({m: len(self.ids) + n for n, m in enumerate(add_ids)})
                self.ids.extend(add_ids)
                A = np.array(add_vecs, np.float32)
                self.E = np.vstack([self.E, A]) if len(self.E) else A

    def vec(self, mid):
        with self.lock:
            p = self.pos.get(mid)
            return None if p is None else self.E[p]

    def vecs(self, mids):
        with self.lock:
            return np.vstack([self.E[self.pos[m]] if m in self.pos else np.zeros(self.E.shape[1] or 384, np.float32) for m in mids])

    def features(self, mids):
        with self.lock:
            return content_features(self.vecs(mids), [self.recs.get(m, {}) for m in mids])

    def _stale(self, built):
        """Rebuild an index only when it is missing, >10 min old, or the catalogue grew >5%."""
        if built is None:
            return True
        n_then, t_then = built
        n_now = len(self.recs)
        return n_now - n_then > max(300, 0.05 * n_then) or (n_now != n_then and time.time() - t_then > 600)

    def plot_index(self):
        """TF-IDF over synopsis + tagline + themes + title: the lexical half of hybrid retrieval,
        catching rare exact words ("mimicry", "slippers") that dense embeddings blur."""
        with self.lock:
            if self._plot is None or self._stale(self._plot_built):
                ids = list(self.recs)
                docs = [" ".join([self.recs[m].get("title") or "", self.recs[m].get("overview") or "",
                                  self.recs[m].get("tagline") or "", " ".join(self.recs[m].get("keywords") or [])])
                        for m in ids]
                vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1, ngram_range=(1, 2),
                                      max_features=400_000)
                self._plot = (vec, vec.fit_transform(docs), ids)
                self._plot_built = (len(ids), time.time())
            return self._plot

    def plot_search(self, text, k=150, restrict=None):
        vec, M, ids = self.plot_index()
        q = vec.transform([text])
        if q.nnz == 0:
            return []
        s = np.asarray((M @ q.T).todense()).ravel()
        order = np.argsort(-s)[: k * 4]
        out = [ids[i] for i in order if s[i] > 0]
        if restrict:
            out = [m for m in out if restrict(self.recs.get(m) or {})]
        return out[:k]

    def plot_scores(self, text, mids):
        vec, M, ids = self.plot_index()
        q = vec.transform([text])
        if q.nnz == 0:
            return np.zeros(len(mids))
        pos = {m: i for i, m in enumerate(ids)} if getattr(self, "_plot_pos_n", None) != len(ids) else self._plot_pos
        self._plot_pos, self._plot_pos_n = pos, len(ids)
        rows = [pos.get(m, -1) for m in mids]
        s = np.asarray((M[[r if r >= 0 else 0 for r in rows]] @ q.T).todense()).ravel()
        s[[n for n, r in enumerate(rows) if r < 0]] = 0
        return s

    def tfidf(self):
        with self.lock:
            if self._tfidf is None or self._stale(self._tfidf_built):
                t0 = time.time()
                ids = list(self.recs)
                soups = [lexical_soup(self.recs[m]) or "_" for m in ids]
                vec = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True, min_df=1)
                M = vec.fit_transform(soups)
                self._tfidf = (vec, M, {m: n for n, m in enumerate(ids)})
                self._tfidf_built = (len(ids), time.time())
                log.info("tf-idf rebuilt over %d movies in %.2fs", len(ids), time.time() - t0)
            return self._tfidf

    def lexical_scores(self, soup_text, mids):
        vec, M, pos = self.tfidf()
        q = vec.transform([soup_text])
        if q.nnz == 0:
            return np.zeros(len(mids))
        rows = [pos.get(m, -1) for m in mids]
        sub = M[[r if r >= 0 else 0 for r in rows]]
        s = np.asarray((sub @ q.T).todense()).ravel()
        s[[n for n, r in enumerate(rows) if r < 0]] = 0
        return s

    def semantic_search(self, qvec, k=300, restrict=None):
        with self.lock:
            if not len(self.ids):
                return []
            s = self.E @ qvec
            order = np.argsort(-s)[: k * 3]
            out = [self.ids[i] for i in order]
        if restrict:
            out = [m for m in out if restrict(self.recs.get(m) or {})]
        return out[:k]

    def size(self):
        return len(self.ids)

