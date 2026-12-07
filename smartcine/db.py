"""SQLite backend: API response cache, movie catalogue, embeddings, feedback, bandit state."""
import json
import sqlite3
import threading
import time

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS http_cache (
    key TEXT PRIMARY KEY, body TEXT NOT NULL, fetched_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS movies (
    id INTEGER PRIMARY KEY,            -- TMDB id
    data TEXT NOT NULL,                -- normalised movie record (JSON)
    popularity REAL, vote_average REAL, vote_count INTEGER,
    release_date TEXT, lang TEXT, updated_at REAL);
CREATE INDEX IF NOT EXISTS idx_movies_lang ON movies(lang);
CREATE TABLE IF NOT EXISTS embeddings (
    id INTEGER PRIMARY KEY, model TEXT NOT NULL, vec BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS feedback (
    user TEXT NOT NULL, movie_id INTEGER NOT NULL, signal REAL NOT NULL,
    kind TEXT NOT NULL, ts REAL NOT NULL, PRIMARY KEY(user, movie_id, kind));
CREATE TABLE IF NOT EXISTS bandit (
    user TEXT NOT NULL, arm TEXT NOT NULL, alpha REAL NOT NULL, beta REAL NOT NULL,
    PRIMARY KEY(user, arm));
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS impressions (
    user TEXT NOT NULL, movie_id INTEGER NOT NULL, arms TEXT NOT NULL, ts REAL NOT NULL,
    PRIMARY KEY(user, movie_id));
"""


class Store:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self._local = threading.local()
        with self.conn() as c:
            c.executescript(SCHEMA)

    def conn(self):
        c = getattr(self._local, "c", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30, check_same_thread=False)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            self._local.c = c
        return c

    # ---------- HTTP cache ----------
    def cache_get(self, key, ttl):
        row = self.conn().execute("SELECT body, fetched_at FROM http_cache WHERE key=?", (key,)).fetchone()
        if row and (ttl is None or time.time() - row[1] < ttl):
            return json.loads(row[0])
        return None

    def cache_put(self, key, body):
        with self.conn() as c:
            c.execute("REPLACE INTO http_cache VALUES (?,?,?)", (key, json.dumps(body), time.time()))

    # ---------- meta (e.g. last monthly refresh) ----------
    def get_meta(self, key):
        row = self.conn().execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key, value):
        with self.conn() as c:
            c.execute("REPLACE INTO meta VALUES (?,?)", (key, value))

    # ---------- catalogue ----------
    def upsert_movies(self, recs):
        rows = [(r["id"], json.dumps(r), r.get("popularity") or 0, r.get("vote_average") or 0,
                 r.get("vote_count") or 0, r.get("release_date") or "", r.get("lang") or "", time.time())
                for r in recs if r and r.get("id")]
        with self.conn() as c:
            c.executemany("REPLACE INTO movies VALUES (?,?,?,?,?,?,?,?)", rows)

    def get_movie(self, mid):
        row = self.conn().execute("SELECT data FROM movies WHERE id=?", (mid,)).fetchone()
        return json.loads(row[0]) if row else None

    def get_movies(self, ids):
        if not ids:
            return {}
        out = {}
        ids = list(ids)
        for k in range(0, len(ids), 900):
            chunk = ids[k:k + 900]
            q = "SELECT id, data FROM movies WHERE id IN (%s)" % ",".join("?" * len(chunk))
            out.update({i: json.loads(d) for i, d in self.conn().execute(q, chunk)})
        return out

    def all_movies(self):
        return [json.loads(d) for (d,) in self.conn().execute("SELECT data FROM movies")]

    def count_movies(self):
        return self.conn().execute("SELECT COUNT(*) FROM movies").fetchone()[0]

    # ---------- embeddings ----------
    def put_embeddings(self, model, ids, mat):
        rows = [(int(i), model, np.asarray(v, dtype=np.float32).tobytes()) for i, v in zip(ids, mat)]
        with self.conn() as c:
            c.executemany("REPLACE INTO embeddings VALUES (?,?,?)", rows)

    def get_embeddings(self, model):
        ids, vecs = [], []
        for i, b in self.conn().execute("SELECT id, vec FROM embeddings WHERE model=?", (model,)):
            ids.append(i)
            vecs.append(np.frombuffer(b, dtype=np.float32))
        return ids, (np.vstack(vecs) if vecs else np.zeros((0, 0), np.float32))

    # ---------- feedback ----------
    def add_feedback(self, user, movie_id, signal, kind):
        with self.conn() as c:
            c.execute("REPLACE INTO feedback VALUES (?,?,?,?,?)", (user, int(movie_id), float(signal), kind, time.time()))

    def remove_feedback(self, user, movie_id, kind):
        with self.conn() as c:
            c.execute("DELETE FROM feedback WHERE user=? AND movie_id=? AND kind=?", (user, int(movie_id), kind))

    def feedback(self, user):
        return [dict(movie_id=m, signal=s, kind=k, ts=t) for m, s, k, t in self.conn().execute(
            "SELECT movie_id, signal, kind, ts FROM feedback WHERE user=? ORDER BY ts", (user,))]

    def reset_user(self, user):
        with self.conn() as c:
            for t in ("feedback", "bandit", "impressions"):
                c.execute(f"DELETE FROM {t} WHERE user=?", (user,))

    # ---------- portable per-user profile (survives hosts that wipe the disk) ----------
    def export_user(self, user, max_impressions=300):
        c = self.conn()
        return {
            "v": 1,
            "feedback": [dict(movie_id=m, signal=s, kind=k, ts=t) for m, s, k, t in c.execute(
                "SELECT movie_id, signal, kind, ts FROM feedback WHERE user=? ORDER BY ts", (user,))],
            "bandit": {a: [al, be] for a, al, be in c.execute(
                "SELECT arm, alpha, beta FROM bandit WHERE user=?", (user,))},
            "impressions": [dict(movie_id=m, arms=json.loads(a), ts=t) for m, a, t in c.execute(
                "SELECT movie_id, arms, ts FROM impressions WHERE user=? ORDER BY ts DESC LIMIT ?",
                (user, max_impressions))],
        }

    def has_user(self, user):
        c = self.conn()
        return any(c.execute(f"SELECT 1 FROM {t} WHERE user=? LIMIT 1", (user,)).fetchone()
                   for t in ("feedback", "bandit"))

    def import_user(self, user, fb, bandit, impressions):
        """Rows must already be validated (see routes.profile_restore)."""
        with self.conn() as c:
            c.executemany("REPLACE INTO feedback VALUES (?,?,?,?,?)",
                          [(user, m, s, k, t) for m, s, k, t in fb])
            c.executemany("REPLACE INTO bandit VALUES (?,?,?,?)",
                          [(user, a, al, be) for a, (al, be) in bandit.items()])
            c.executemany("REPLACE INTO impressions VALUES (?,?,?,?)",
                          [(user, m, json.dumps(a), t) for m, a, t in impressions])

    # ---------- bandit ----------
    def bandit_state(self, user):
        return {a: (al, be) for a, al, be in self.conn().execute(
            "SELECT arm, alpha, beta FROM bandit WHERE user=?", (user,))}

    def bandit_update(self, user, arm, d_alpha, d_beta, prior=(1.0, 1.0)):
        with self.conn() as c:
            c.execute("INSERT OR IGNORE INTO bandit VALUES (?,?,?,?)", (user, arm, prior[0], prior[1]))
            c.execute("UPDATE bandit SET alpha=alpha+?, beta=beta+? WHERE user=? AND arm=?",
                      (d_alpha, d_beta, user, arm))

    def log_impressions(self, user, items):
        """items: list of (movie_id, {arm: credit})"""
        with self.conn() as c:
            c.executemany("REPLACE INTO impressions VALUES (?,?,?,?)",
                          [(user, int(m), json.dumps(a), time.time()) for m, a in items])

    def impression(self, user, movie_id):
        row = self.conn().execute("SELECT arms FROM impressions WHERE user=? AND movie_id=?",
                                  (user, int(movie_id))).fetchone()
        return json.loads(row[0]) if row else None
