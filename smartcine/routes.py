"""HTTP API + pages. The product is the chat assistant; each recommended movie opens a
dedicated movie page (/movie/<id>)."""
import math
import json
import random
import time
import uuid

from flask import Blueprint, current_app, jsonify, render_template, request

from .config import ROOT
from .nlp import Intent, describe
from .tmdb import LANGUAGES, TMDBError, img

bp = Blueprint("smartcine", __name__)


def sc():
    return current_app.extensions["smartcine"]


def uid():
    # The front end sends a per-browser id in X-User (works inside the github.io iframe, where
    # third-party cookies are blocked); the cookie is the fallback for plain API clients.
    h = (request.headers.get("X-User") or "").strip()
    if h and len(h) <= 64 and h.replace("-", "").isalnum():
        return h
    return request.cookies.get("sc_uid") or "anon"


_FOREGROUND = ("/api/chat", "/api/movie", "/api/feedback", "/api/profile")


@bp.before_app_request
def _mark_busy():
    if request.path.startswith(_FOREGROUND):
        request.environ["sc.busy"] = True
        cat = sc()["catalog"]
        with cat.lock:
            cat.active_requests += 1


@bp.teardown_app_request
def _mark_idle(_exc=None):
    if request.environ.pop("sc.busy", False):
        cat = sc()["catalog"]
        with cat.lock:
            cat.active_requests = max(0, cat.active_requests - 1)


@bp.after_app_request
def ensure_cookie(resp):
    if request.path == "/api/health":   # polled by the github.io front door while the app wakes up
        resp.headers["Access-Control-Allow-Origin"] = "*"
    if not request.cookies.get("sc_uid"):
        resp.set_cookie("sc_uid", uuid.uuid4().hex, max_age=3600 * 24 * 365, samesite="Lax")
    return resp


@bp.errorhandler(TMDBError)
def tmdb_error(e):
    return jsonify(error="TMDB unavailable: " + str(e)[:160]), 503


def card(r):
    if not r:
        return None
    return {k: r.get(k) for k in ("id", "title", "year", "release_date", "lang", "genres", "vote_average",
                                  "vote_count", "overview", "runtime", "channels", "reasons", "score", "directors")} | {
        "poster": img(r.get("poster_path"), "w342"), "backdrop": img(r.get("backdrop_path"), "w780"),
        "language": LANGUAGES.get(r.get("lang"), r.get("lang"))}


# ------------------------------------------------------------------ pages
@bp.get("/")
def index():
    return render_template("chat.html", configured=sc()["tmdb"].configured)


@bp.get("/movie/<int:mid>")
def movie_page(mid):
    return render_template("movie.html", mid=mid)


@bp.get("/lab")
def lab():
    return render_template("lab.html")


# ------------------------------------------------------------------ movie details
@bp.get("/api/movie/<int:mid>")
def movie(mid):
    e = sc()["engine"]
    user = uid()
    r = e.details(mid)
    if not r:
        return jsonify(error="not found"), 404
    e.feedback(user, mid, "click")
    fb = {f["kind"] for f in sc()["store"].feedback(user) if f["movie_id"] == mid}
    out = card(r) | {k: r.get(k) for k in ("tagline", "directors", "writers", "composer", "keywords", "trailer",
                                           "videos", "watch", "certification", "imdb_id", "original_title",
                                           "budget", "revenue", "status", "homepage", "companies", "spoken")}
    out["backdrop"] = img(r.get("backdrop_path"), "original")
    out["logo"] = img(r.get("logo_path"), "w500")
    out["cast"] = [{"name": c["name"], "character": c["character"], "profile": img(c.get("profile"), "w185")}
                   for c in r.get("cast", [])[:12]]
    out["state"] = {"liked": "like" in fb, "disliked": "dislike" in fb, "listed": "list" in fb}
    out["why"] = sc()["store"].impression(user, mid)
    return jsonify(out)


@bp.get("/api/movie/<int:mid>/more")
def movie_more(mid):
    e = sc()["engine"]
    more = e.recommend(uid(), k=12, seed_ids=[mid], exclude=[mid], diversity=0.8, explain=True)
    return jsonify(items=[card(x) for x in more["items"]])


# ------------------------------------------------------------------ chat
GREETING = ("Hi! I'm SmartCine. Describe what you feel like watching in your own words, for example "
            "*Tamil thrillers with Vijay Sethupathi*, *something like Interstellar but under 2 hours*, "
            "*feel-good Malayalam movies rated 7+* or *upcoming Telugu action*.")
HELP = ("You can combine **genres** (sci-fi, rom-com, horror…), **languages** (Tamil, Hindi, Korean…), "
        "**people** (actors or directors, typos are fine), **eras** (90s, after 2015, latest, upcoming), "
        "**quality** (rated 8+, hidden gems), **runtime** (under 2 hours), **seeds** (like Vikram) and "
        "**exclusions** (no horror). Follow up with *more*, *only Tamil* or *newer ones*. "
        "Liking a movie on its page teaches me your taste instantly.")
STARTERS = ["Tamil thrillers with Vijay Sethupathi", "Feel-good Malayalam movies rated 7+",
            "Something like Interstellar but under 2 hours", "90s Hindi romantic movies",
            "Upcoming Telugu action", "Mind-bending Korean films", "Hidden gems from the last 5 years",
            "Lokesh Kanagaraj movies", "Best anime movies", "Heist movies after 2015"]


@bp.post("/api/chat")
def chat():
    body = request.get_json(force=True) or {}
    msg = (body.get("message") or "").strip()[:400]
    state = body.get("state") or {}
    diversity = float(body.get("diversity", 0.75))
    rerank = body.get("rerank", "dpp")
    user = uid()
    t0 = time.time()
    it = sc()["parser"].parse(msg)
    if it.kind == "greet":
        return jsonify(answer=GREETING, items=[], state={}, related=random.sample(STARTERS, 4))
    if it.kind == "help":
        return jsonify(answer=HELP, items=[], state=state, related=random.sample(STARTERS, 4))
    if it.kind == "thanks":
        return jsonify(answer="Anytime. Enjoy the movie! Liking it on its page will sharpen my next picks.", items=[], state=state)
    if it.kind == "reset":
        return jsonify(answer="Fresh start. What are you in the mood for?", items=[], state={}, related=random.sample(STARTERS, 4))
    shown = state.get("shown", [])
    if it.kind == "more":
        if not state.get("intent"):
            return jsonify(answer="Tell me what you feel like watching first.", items=[], state=state, related=random.sample(STARTERS, 4))
        it = Intent(**state["intent"])
        it.kind = "more"
        it.page = (it.page or 1) + 1
    elif state.get("intent") and _looks_like_refinement(msg, it):
        it = it.merge(state["intent"])
        shown = []
    else:
        shown = []
    parse_ms = int((time.time() - t0) * 1000)
    k = it.count if it.count != 20 else 12
    res = sc()["engine"].recommend(user, it, k=k, exclude=shown, diversity=diversity, rerank=rerank)
    summary = describe(it)
    relaxed = []
    if not res["items"] and it.kind != "more":
        # relaxation ladder: drop the softest constraint first, keep people / language / seeds
        for label, fields in (("genre", {"genres": [], "keywords": []}),
                              ("rating", {"min_rating": None, "min_votes": None, "max_votes": None}),
                              ("runtime", {"max_runtime": None, "min_runtime": None}),
                              ("year range", {"year_from": None, "year_to": None}),
                              ("excluded genres", {"exclude_genres": []})):
            if not any(getattr(it, f) for f in fields):
                continue
            it = Intent(**{**it.to_dict(), **fields})
            relaxed.append(label)
            res = sc()["engine"].recommend(user, it, k=k, exclude=shown, diversity=diversity, rerank=rerank)
            if res["items"]:
                break
    items = [card(r) | {"people_match": r.get("people_match"), "text_match": r.get("text_match")} for r in res["items"]]
    answer = _compose(it, items, describe(it), user)
    if relaxed and items:
        answer = (f"Nothing matched **{summary}** exactly, so I relaxed the {' and '.join(relaxed)} "
                  f"filter.\n\n") + answer
    return jsonify(answer=answer, items=items, understood=_chips(it),
                   related=_related(it, items), summary=summary,
                   state={"intent": it.to_dict(), "shown": shown + [x["id"] for x in items]},
                   debug=res["debug"] | {"parse_ms": parse_ms})


def _compose(it, items, summary, user):
    """Short Perplexity-style answer: one framing sentence, a top pick with its reason, a few alternates."""
    if not items:
        return (f"I couldn't find any {summary}. Try loosening a constraint: drop the year range, the minimum "
                "rating or one of the genres.")
    if it.kind == "more":
        return f"Here are more **{summary}**."
    top = items[0]
    yr = f" ({top['year']})" if top.get("year") else ""
    names = [p["name"] for p in it.people]
    if names and top.get("people_match") == len(names) and (len(names) >= 2 or it.text):
        # known-item style question ("the Malayalam movie with Kamal Haasan and Jayaram...")
        both = " and ".join(names)
        out = f"The best match is **{top['title']}{yr}**: it features {both}"
        if top.get("directors"):
            out += f", directed by {top['directors'][0]}"
        out += "."
        if top.get("overview"):
            out += f" {top['overview'].split('. ')[0].rstrip('.')[:260]}."
        others = [m["title"] + (f" ({m['year']})" if m.get("year") else "") for m in items[1:6]
                  if m.get("people_match") == len(names)]
        if others:
            out += f"\n\nOther films with {both} together: {', '.join(others)}."
        rest = [m["title"] for m in items[1:] if m.get("people_match") != len(names)][:3]
        if rest:
            out += f"\n\nRelated: {', '.join(rest)}."
        return out
    import re as _re
    if len(_re.findall(r"[a-z]{4,}", (it.text or "").lower())) >= 3 and (top.get("text_match") or 0) >= 0.4:
        # plot-description question: answer with the identified title
        out = f"This sounds like **{top['title']}{yr}**"
        out += f", directed by {top['directors'][0]}." if top.get("directors") else "."
        if top.get("overview"):
            out += f" {top['overview'][:320].rsplit(' ', 1)[0] if len(top['overview']) > 320 else top['overview']}"
        alts = [m["title"] + (f" ({m['year']})" if m.get("year") else "") for m in items[1:4]]
        if alts:
            out += f"\n\nIf that's not it, it might be: {', '.join(alts)}."
        return out
    personal = bool(sc()["engine"].user_history(user))
    lead = f"Here are **{len(items)} {summary}**, ranked by SmartCine's hybrid recommender" + \
        (" and tuned to your taste." if personal else ".")
    top = items[0]
    yr = f" ({top['year']})" if top.get("year") else ""
    rating = f", rated {top['vote_average']:.1f}/10" if top.get("vote_count") and top.get("vote_average") else ""
    pick = f"\n\n**Top pick: {top['title']}{yr}**{rating}."
    why = (top.get("reasons") or [{}])[0].get("text")
    if why:
        pick += f" {why}."
    if top.get("overview"):
        first = top["overview"].split(". ")[0].rstrip(".")
        pick += f" {first[:240]}."
    others = [m["title"] for m in items[1:4]]
    tail = f"\n\nAlso worth a look: {', '.join(others)}." if others else ""
    return lead + pick + tail


def _related(it, items):
    out = []
    if items:
        out.append(f"More like {items[0]['title']}")
    if not it.languages:
        out.append("Only Tamil ones")
    elif it.languages != ["en"]:
        out.append("Similar but in English")
    if not it.year_from:
        out.append("Only from the last 5 years")
    if not it.min_rating:
        out.append("Only highly rated ones")
    out.append("Show more")
    return out[:4]


def _looks_like_refinement(msg, it):
    m = msg.lower().strip()
    if it.seeds or (it.people and it.genres):
        return False
    starts = ("only", "just", "but", "now", "make it", "and", "also", "less", "no ", "without", "newer", "older",
              "in ", "from", "with", "what about", "how about", "similar but", "something lighter", "show")
    return bool(len(m.split()) <= 7 and (m.startswith(starts) or not (it.genres or it.people or it.seeds)))


def _chips(it):
    c = [LANGUAGES.get(l, l) for l in it.languages] + list(it.genres)
    c += ["No " + g for g in it.exclude_genres] + [p["name"] for p in it.people]
    c += ["Like " + s["title"] for s in it.seeds]
    if it.text:
        c.append(f"“{it.text}”")
    if it.year_from or it.year_to:
        c.append(f"{it.year_from or '…'}–{it.year_to or 'now'}")
    if it.min_rating:
        c.append(f"{it.min_rating:g}★+")
    if it.max_runtime:
        c.append(f"≤ {it.max_runtime} min")
    if it.sort:
        c.append({"recent": "Latest", "upcoming": "Upcoming", "rating": "Top rated", "gems": "Hidden gems",
                  "popular": "Popular"}.get(it.sort, it.sort))
    return c


# ------------------------------------------------------------------ feedback & profile
@bp.post("/api/feedback")
def feedback():
    b = request.get_json(force=True) or {}
    mid, action = int(b["movie_id"]), b["action"]
    e = sc()["engine"]
    if not sc()["store"].get_movie(mid):
        e.details(mid)
    e.feedback(uid(), mid, action)
    return jsonify(ok=True)


@bp.get("/api/profile")
def profile():
    user = uid()
    st = sc()["store"]
    fb = st.feedback(user)
    recs = st.get_movies([f["movie_id"] for f in fb])
    _, post = sc()["engine"].thompson_weights(user, sample=False)
    return jsonify(feedback=[f | {"movie": card(recs.get(f["movie_id"]))} for f in fb], bandit=post)


@bp.post("/api/reset")
def reset():
    sc()["store"].reset_user(uid())
    return jsonify(ok=True)


# ------------------------------------------------------------------ portable profile
# Free hosts wipe the server's disk when the app sleeps. The browser keeps a copy of the
# visitor's likes, My List and learned channel weights (localStorage) and hands it back here,
# so personalisation survives restarts without any server-side database.
@bp.get("/api/profile/export")
def profile_export():
    return jsonify(sc()["store"].export_user(uid()))


def _num(x, lo=-1e9, hi=1e9):
    x = float(x)
    if not math.isfinite(x) or not lo <= x <= hi:
        raise ValueError(x)
    return x


@bp.post("/api/profile/restore")
def profile_restore():
    from .recsys.engine import ARMS
    user, st = uid(), sc()["store"]
    if st.has_user(user):
        return jsonify(restored=False, reason="already present")
    b = request.get_json(force=True, silent=True) or {}
    fb, bandit, imps = [], {}, []
    try:
        for f in (b.get("feedback") or [])[:2000]:
            kind = str(f["kind"])
            if kind in ("like", "dislike", "list", "seen"):
                fb.append((int(f["movie_id"]), _num(f.get("signal", 1.0), -10, 10), kind, _num(f.get("ts", 0), 0, 1e11)))
        for arm, ab in (b.get("bandit") or {}).items():
            if arm in ARMS:
                bandit[arm] = (_num(ab[0], 0.01, 1e6), _num(ab[1], 0.01, 1e6))
        for im in (b.get("impressions") or [])[:500]:
            arms = {str(a): _num(v, -1e3, 1e3) for a, v in (im.get("arms") or {}).items() if a in ARMS}
            imps.append((int(im["movie_id"]), arms, _num(im.get("ts", 0), 0, 1e11)))
    except (KeyError, TypeError, ValueError, IndexError):
        return jsonify(error="bad profile"), 400
    st.import_user(user, fb, bandit, imps)
    # re-fetch the liked / listed movies in the background so My List shows posters again
    e = sc()["engine"]
    missing = [m for m in {m for m, *_ in fb} if not st.get_movie(m)][:300]
    if missing:
        for m in missing:
            e.pool.submit(_safe_details, e, m)
    return jsonify(restored=True, feedback=len(fb), arms=len(bandit), impressions=len(imps))


def _safe_details(engine, mid):
    try:
        engine.details(mid)
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ monthly refresh
@bp.post("/api/admin/refresh")
def admin_refresh():
    token = current_app.config.get("REFRESH_TOKEN")
    if not token or request.headers.get("X-Refresh-Token") != token:
        return jsonify(error="forbidden"), 403
    from . import scheduler
    if request.args.get("wait"):
        # Serverless hosts (Cloud Run) only give the container CPU while a request is open,
        # so the monthly job asks for the refresh to run inside this request.
        info = scheduler.refresh_month(sc()["engine"])
        sc()["catalog"].wait()
        return jsonify(ok=True, done=True, refresh=info, catalogue=sc()["catalog"].size())
    import threading
    threading.Thread(target=scheduler.refresh_month, args=(sc()["engine"],), daemon=True).start()
    return jsonify(ok=True, started=True, last=scheduler.last_refresh(sc()["store"])), 202


@bp.get("/api/health")
def health():
    from . import scheduler
    return jsonify(ok=True, catalogue=sc()["catalog"].size(), last_refresh=scheduler.last_refresh(sc()["store"]))


# ------------------------------------------------------------------ research lab
@bp.get("/api/lab")
def lab_data():
    res_path = ROOT / "docs" / "results.json"
    meta_path = ROOT / "models" / "cf_meta.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else None
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    _, post = sc()["engine"].thompson_weights(uid(), sample=False)
    from . import scheduler
    return jsonify(results=results, meta=meta, bandit=post, prior=sc()["engine"].prior,
                   last_refresh=scheduler.last_refresh(sc()["store"]),
                   catalogue=sc()["catalog"].size(), cf_items=sc()["cf"].n if sc()["cf"].ok else 0,
                   embedder=sc()["embedder"].model_name if sc()["embedder"].available else None)
