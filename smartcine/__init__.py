"""SmartCine v2 - conversational, research-grade hybrid movie recommender."""
import logging
import threading

from flask import Flask

from .config import Config
from .db import Store
from .nlp import QueryParser
from .recsys.embed import Embedder
from .recsys.engine import Engine
from .recsys.models import CatalogIndex, CFModel
from .tmdb import TMDB

log = logging.getLogger("smartcine")


def create_app(cfg=Config, warm=True):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    app = Flask(__name__)
    app.config.from_object(cfg)
    app.json.sort_keys = False  # keep ranked dicts (model tables, channel shares) in order
    store = Store(cfg.DB_PATH)
    tmdb = TMDB(cfg, store)
    embedder = Embedder(cfg.EMBED_MODEL, cfg.EMBED_CACHE)
    catalog = CatalogIndex(store, embedder, cfg.EMBED_MODEL)
    cf = CFModel(cfg.MODEL_DIR / "cf_models.npz", cfg.EMBED_MODEL if embedder.available else None)
    engine = Engine(tmdb, store, catalog, cf, embedder, cfg)
    app.extensions["smartcine"] = dict(store=store, tmdb=tmdb, catalog=catalog, cf=cf, engine=engine,
                                       parser=QueryParser(tmdb), embedder=embedder)

    from .routes import bp
    app.register_blueprint(bp)

    if warm and tmdb.configured:
        threading.Thread(target=_warm, args=(engine,), daemon=True).start()
        from . import scheduler
        scheduler.start(engine)   # month-end catalogue refresh (+ catch-up after downtime)
    return app


def _warm(engine):
    """Background warm-up: pull this week's lists into the local catalogue + embed them."""
    from .sync import sync_lists
    try:
        sync_lists(engine, light=True)
    except Exception as e:  # noqa: BLE001
        log.warning("warm-up sync failed: %s", e)
