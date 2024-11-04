"""Content feature vector used by the CB2CF cold-start bridge. Must be identical at
training time and serving time, so it lives in one place."""
import numpy as np

from ..tmdb import GENRES

GENRE_LIST = sorted(GENRES.values())
LANG_LIST = ["en", "fr", "es", "de", "it", "ja", "ko", "zh", "cn", "hi", "ta", "te", "ml", "kn", "ru", "sv"]


def side_features(m):
    g = np.zeros(len(GENRE_LIST), np.float32)
    for x in m.get("genres", []):
        if x in GENRE_LIST:
            g[GENRE_LIST.index(x)] = 1
    lang = np.zeros(len(LANG_LIST) + 1, np.float32)
    lang[LANG_LIST.index(m["lang"]) if m.get("lang") in LANG_LIST else -1] = 1
    year = (m.get("year") or 2000)
    num = np.array([
        np.log1p(m.get("vote_count") or 0) / 10.0,
        (m.get("vote_average") or 0) / 10.0,
        (year - 1990) / 30.0,
        ((m.get("runtime") or 110) - 110) / 60.0,
    ], np.float32)
    return np.concatenate([g, lang, num])


def content_features(emb, recs):
    """emb: (n,384) normalised sentence embeddings aligned with recs."""
    side = np.vstack([side_features(r) for r in recs])
    return np.hstack([emb, side * 0.5]).astype(np.float32)
