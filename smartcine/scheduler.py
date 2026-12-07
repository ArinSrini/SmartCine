"""Monthly catalogue refresh.

SmartCine never stores a frozen dataset: movies come live from TMDB. On top of that, once a
month (at month end, plus a catch-up if the app was offline then) it pulls everything that
was released or announced recently in every supported language, so new films are searchable,
embedded and recommendable without anyone touching the code.

Three ways it runs:
  * automatically inside the app (background thread, checks every 6 hours);
  * `flask --app app refresh` from a terminal;
  * POST /api/admin/refresh with the X-Refresh-Token header (used by the monthly GitHub Action
    to wake and refresh the hosted Hugging Face Space).
"""
import calendar
import datetime as dt
import json
import logging
import os
import threading
import time

from .sync import _safe, sync_lists
from .tmdb import normalize

log = logging.getLogger(__name__)
REFRESH_LANGS = ("en", "ta", "te", "ml", "hi", "kn", "bn", "mr", "ko", "ja", "fr", "es")
CHECK_EVERY = 6 * 3600
_lock = threading.Lock()


def refresh_month(engine, days_back=45, days_ahead=90, pages=5):
    """Pull this month's releases and upcoming films in every language + the current lists."""
    if not _lock.acquire(blocking=False):
        log.info("refresh already running")
        return None
    try:
        t0 = time.time()
        api, reg = engine.tmdb, engine.cfg.TMDB_REGION
        today = dt.date.today()
        start = (today - dt.timedelta(days=days_back)).isoformat()
        end = (today + dt.timedelta(days=days_ahead)).isoformat()
        before = engine.store.count_movies()
        n_lists = sync_lists(engine, light=False)
        jobs = [lambda l=l, p=p: api.discover(ttl=3600, **{
                    "with_original_language": l, "primary_release_date.gte": start,
                    "primary_release_date.lte": end, "sort_by": "popularity.desc", "page": p})
                for l in REFRESH_LANGS for p in range(1, pages + 1)]
        recs = {}
        for res in engine.pool.map(_safe, jobs):
            for r in (res or {}).get("results") or []:
                rec = normalize(r, reg)
                if rec and rec.get("poster_path"):
                    recs[rec["id"]] = rec
        engine.catalog.ensure(list(recs.values()), inline=0)
        added = engine.store.count_movies() - before
        info = {"at": dt.datetime.now().isoformat(timespec="seconds"), "new_movies": max(added, 0),
                "recent_releases_seen": len(recs), "list_movies_seen": n_lists,
                "seconds": round(time.time() - t0, 1)}
        engine.store.set_meta("last_refresh", json.dumps(info))
        log.info("monthly refresh done: %s", info)
        return info
    finally:
        _lock.release()


def last_refresh(store):
    raw = store.get_meta("last_refresh")
    return json.loads(raw) if raw else None


def is_due(store, now=None):
    """Due on the last day of the month (from 18:00), or as a catch-up when the last refresh
    happened before the current month started (e.g. the app was off at month end)."""
    now = now or dt.datetime.now()
    last = last_refresh(store)
    last_at = dt.datetime.fromisoformat(last["at"]) if last else None
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if last_at is None or last_at < month_start:
        return True
    last_day = calendar.monthrange(now.year, now.month)[1]
    month_end_window = now.replace(day=last_day, hour=18, minute=0, second=0, microsecond=0)
    return now >= month_end_window and last_at < month_end_window


def start(engine):
    if os.getenv("SMARTCINE_AUTO_REFRESH", "1") == "0":
        log.info("automatic monthly refresh disabled")
        return

    def loop():
        time.sleep(30)  # let the app finish starting
        while True:
            try:
                if is_due(engine.store):
                    refresh_month(engine)
            except Exception as e:  # noqa: BLE001
                log.warning("scheduled refresh failed: %s", e)
            time.sleep(CHECK_EVERY)

    threading.Thread(target=loop, daemon=True, name="smartcine-monthly-refresh").start()
