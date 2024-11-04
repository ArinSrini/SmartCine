"""Catalogue sync: pulls fresh lists from TMDB into the local SQLite backend and embeds them.

`flask --app app sync` (or `python -m smartcine.sync`) runs a fuller sync; the app also
does a light one in the background on every start, so new releases show up automatically.
"""
import logging
import time

from .tmdb import normalize

log = logging.getLogger(__name__)


def sync_lists(engine, light=False):
    t0 = time.time()
    api = engine.tmdb
    reg = engine.cfg.TMDB_REGION
    y = time.localtime().tm_year
    today = time.strftime("%Y-%m-%d")
    pages = 2 if light else 5
    jobs = []
    for p in range(1, pages + 1):
        jobs += [lambda p=p: api.trending("week", p), lambda p=p: api.list("now_playing", p, region=reg),
                 lambda p=p: api.list("popular", p), lambda p=p: api.list("top_rated", p),
                 lambda p=p: api.discover(**{"primary_release_date.gte": today, "sort_by": "popularity.desc", "page": p})]
    for lang in ("ta", "hi", "te", "ml", "kn", "ko", "ja", "fr", "es"):
        for p in range(1, (2 if light else 4)):
            jobs.append(lambda lang=lang, p=p: api.discover(**{"with_original_language": lang, "sort_by": "popularity.desc", "page": p, "vote_count.gte": 5}))
            jobs.append(lambda lang=lang, p=p: api.discover(**{"with_original_language": lang, "sort_by": "vote_average.desc", "vote_count.gte": 100, "page": p}))
        jobs.append(lambda lang=lang: api.discover(**{"with_original_language": lang, "sort_by": "popularity.desc", "primary_release_date.gte": f"{y - 1}-01-01", "primary_release_date.lte": today}))
    recs = []
    for res in engine.pool.map(_safe, jobs):
        for r in (res or {}).get("results") or []:
            n = normalize(r, reg)
            if n and n.get("poster_path"):
                recs.append(n)
    uniq = {r["id"]: r for r in recs}
    engine.catalog.ensure(list(uniq.values()), inline=0)
    log.info("catalogue sync: %d movies from %d calls in %.1fs (catalogue size %d)",
             len(uniq), len(jobs), time.time() - t0, engine.catalog.size())
    return len(uniq)


def _safe(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        log.debug("sync call failed: %s", e)
        return None


if __name__ == "__main__":
    from . import create_app
    a = create_app(warm=False)
    sync_lists(a.extensions["smartcine"]["engine"], light=False)
