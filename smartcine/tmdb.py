"""Thin TMDB v3 client with retry, rate-limit back-off and a SQLite response cache.

Nothing is bulk-downloaded: movies are pulled live from TMDB on demand and the
responses are cached in the local SQLite backend (instance/smartcine.db).
"""
import hashlib
import json
import logging
import time

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

log = logging.getLogger(__name__)
API = "https://api.themoviedb.org/3"
IMG = "https://image.tmdb.org/t/p"

GENRES = {28: "Action", 12: "Adventure", 16: "Animation", 35: "Comedy", 80: "Crime",
          99: "Documentary", 18: "Drama", 10751: "Family", 14: "Fantasy", 36: "History",
          27: "Horror", 10402: "Music", 9648: "Mystery", 10749: "Romance",
          878: "Science Fiction", 10770: "TV Movie", 53: "Thriller", 10752: "War", 37: "Western"}
GENRE_IDS = {v.lower(): k for k, v in GENRES.items()}

LANGUAGES = {"en": "English", "ta": "Tamil", "hi": "Hindi", "te": "Telugu", "ml": "Malayalam",
             "kn": "Kannada", "bn": "Bengali", "mr": "Marathi", "ko": "Korean", "ja": "Japanese",
             "zh": "Chinese", "cn": "Cantonese", "fr": "French", "es": "Spanish", "de": "German",
             "it": "Italian", "pt": "Portuguese", "ru": "Russian", "tr": "Turkish", "th": "Thai",
             "id": "Indonesian", "sv": "Swedish", "da": "Danish", "no": "Norwegian", "pl": "Polish",
             "fa": "Persian", "ar": "Arabic", "he": "Hebrew", "tl": "Tagalog", "pa": "Punjabi"}


class TMDBError(RuntimeError):
    pass


class TMDB:
    def __init__(self, cfg, store=None):
        self.cfg = cfg
        self.store = store
        if not (cfg.TMDB_READ_TOKEN or cfg.TMDB_API_KEY):
            log.warning("No TMDB credentials configured - set TMDB_READ_TOKEN in .env")
        s = requests.Session()
        retry = Retry(total=4, backoff_factor=0.6, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=("GET",), respect_retry_after_header=True)
        s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=32))
        s.headers["accept"] = "application/json"
        if cfg.TMDB_READ_TOKEN:
            s.headers["Authorization"] = f"Bearer {cfg.TMDB_READ_TOKEN}"
        self.s = s

    @property
    def configured(self):
        return bool(self.cfg.TMDB_READ_TOKEN or self.cfg.TMDB_API_KEY)

    def get(self, path, ttl=3600, **params):
        params = {k: v for k, v in params.items() if v not in (None, "", [])}
        params.setdefault("language", self.cfg.TMDB_LANGUAGE)
        key = hashlib.sha1((path + json.dumps(params, sort_keys=True)).encode()).hexdigest()
        if self.store is not None and ttl:
            hit = self.store.cache_get(key, ttl)
            if hit is not None:
                return hit
        if not self.configured:
            raise TMDBError("TMDB credentials missing")
        if self.cfg.TMDB_API_KEY and not self.cfg.TMDB_READ_TOKEN:
            params["api_key"] = self.cfg.TMDB_API_KEY
        try:
            r = self.s.get(f"{API}{path}", params=params, timeout=12)
        except requests.RequestException as e:
            # Serve stale cache if the network is down.
            if self.store is not None:
                stale = self.store.cache_get(key, None)
                if stale is not None:
                    return stale
            raise TMDBError(str(e)) from e
        if r.status_code == 404:
            return None
        if not r.ok:
            raise TMDBError(f"TMDB {r.status_code}: {r.text[:200]}")
        body = r.json()
        if self.store is not None and ttl:
            self.store.cache_put(key, body)
        return body

    # ----- convenience endpoints -----
    def movie(self, mid, ttl=7 * 86400):
        return self.get(f"/movie/{mid}", ttl=ttl, include_image_language="en,null",
                        append_to_response="credits,keywords,videos,watch/providers,release_dates,recommendations,similar,images")

    def list(self, kind, page=1, ttl=6 * 3600, region=None):
        # kind: now_playing | upcoming | popular | top_rated
        return self.get(f"/movie/{kind}", ttl=ttl, page=page, region=region)

    def trending(self, window="week", page=1, ttl=6 * 3600):
        return self.get(f"/trending/movie/{window}", ttl=ttl, page=page)

    def discover(self, ttl=6 * 3600, **params):
        params.setdefault("include_adult", "false")
        return self.get("/discover/movie", ttl=ttl, **params)

    def search_movie(self, q, ttl=86400, **kw):
        return self.get("/search/movie", ttl=ttl, query=q, include_adult="false", **kw)

    def search_person(self, q, ttl=86400):
        return self.get("/search/person", ttl=ttl, query=q, include_adult="false")

    def person_credits(self, pid, ttl=7 * 86400):
        """Complete filmography (all languages, all years) for one person."""
        return self.get(f"/person/{pid}/movie_credits", ttl=ttl)

    def search_keyword(self, q, ttl=7 * 86400):
        return self.get("/search/keyword", ttl=ttl, query=q)

    def reviews(self, mid, ttl=86400):
        return self.get(f"/movie/{mid}/reviews", ttl=ttl, language="en-US")


def img(path, size="w500"):
    return f"{IMG}/{size}{path}" if path else None


def normalize(m, region="IN"):
    """Convert a TMDB movie payload (list item or full details) into our record."""
    if not m or not m.get("id"):
        return None
    genres = [g["name"] for g in m.get("genres", [])] or [GENRES.get(g, "") for g in m.get("genre_ids", [])]
    genres = [g for g in genres if g]
    credits = m.get("credits") or {}
    cast = [{"id": c["id"], "name": c["name"], "character": c.get("character", ""),
             "profile": c.get("profile_path")} for c in (credits.get("cast") or [])[:12]]
    crew = credits.get("crew") or []
    directors = [c["name"] for c in crew if c.get("job") == "Director"]
    writers = list(dict.fromkeys(c["name"] for c in crew if c.get("department") == "Writing"))[:3]
    composer = [c["name"] for c in crew if c.get("job") == "Original Music Composer"][:1]
    kw = (m.get("keywords") or {}).get("keywords") or []
    videos = (m.get("videos") or {}).get("results") or []
    trailer = next((v["key"] for v in videos if v.get("site") == "YouTube" and v.get("type") == "Trailer"), None) \
        or next((v["key"] for v in videos if v.get("site") == "YouTube"), None)
    prov = ((m.get("watch/providers") or {}).get("results") or {}).get(region) or {}

    def plist(*keys):
        out, seen = [], set()
        for key in keys:
            for p in prov.get(key) or []:
                if p["provider_name"] not in seen:
                    seen.add(p["provider_name"])
                    out.append({"name": p["provider_name"], "logo": img(p.get("logo_path"), "w92")})
        return out[:8]
    providers = plist("flatrate")
    watch = {"flatrate": providers, "free": plist("free", "ads"), "rent": plist("rent"), "buy": plist("buy"),
             "link": prov.get("link")}
    vids = [{"key": v["key"], "name": v.get("name", ""), "type": v.get("type", "")} for v in videos
            if v.get("site") == "YouTube" and v.get("type") in ("Trailer", "Teaser", "Clip", "Featurette")]
    vids.sort(key=lambda v: {"Trailer": 0, "Teaser": 1}.get(v["type"], 2))
    logos = sorted((m.get("images") or {}).get("logos") or [],
                   key=lambda l: (l.get("iso_639_1") != "en", -(l.get("vote_average") or 0)))
    cert = ""
    for rd in (m.get("release_dates") or {}).get("results", []):
        if rd.get("iso_3166_1") in (region, "US"):
            c = next((x.get("certification") for x in rd.get("release_dates", []) if x.get("certification")), "")
            if c:
                cert = c
                if rd.get("iso_3166_1") == region:
                    break
    rel = m.get("release_date") or ""
    rec = {
        "id": m["id"], "title": m.get("title") or m.get("original_title"),
        "original_title": m.get("original_title"), "overview": m.get("overview") or "",
        "tagline": m.get("tagline") or "", "release_date": rel, "year": int(rel[:4]) if rel[:4].isdigit() else None,
        "lang": m.get("original_language") or "", "genres": genres,
        "keywords": [k["name"] for k in kw][:25], "cast": cast, "directors": directors,
        "writers": writers, "composer": composer, "runtime": m.get("runtime"),
        "vote_average": m.get("vote_average") or 0, "vote_count": m.get("vote_count") or 0,
        "popularity": m.get("popularity") or 0, "poster_path": m.get("poster_path"),
        "backdrop_path": m.get("backdrop_path"), "imdb_id": m.get("imdb_id"), "trailer": trailer,
        "providers": providers, "certification": cert, "detailed": "credits" in m,
    }
    if "credits" in m:  # full details payload
        rec.update(watch=watch, videos=vids[:8], logo_path=logos[0]["file_path"] if logos else None,
                   budget=m.get("budget") or 0, revenue=m.get("revenue") or 0, status=m.get("status") or "",
                   homepage=m.get("homepage") or "",
                   companies=[{"name": c["name"], "logo": img(c.get("logo_path"), "w185")}
                              for c in (m.get("production_companies") or [])[:4]],
                   spoken=[l.get("english_name") or l.get("name") for l in (m.get("spoken_languages") or [])][:4])
    if "recommendations" in m:
        rec["tmdb_recs"] = [r["id"] for r in (m["recommendations"].get("results") or [])[:20]]
    if "similar" in m:
        rec["tmdb_similar"] = [r["id"] for r in (m["similar"].get("results") or [])[:20]]
    return rec


def side_items(m):
    """Lightweight records for recommendation/similar lists embedded in a details payload."""
    out = []
    for key in ("recommendations", "similar"):
        for r in ((m or {}).get(key) or {}).get("results") or []:
            out.append(normalize(r))
    return [o for o in out if o]
