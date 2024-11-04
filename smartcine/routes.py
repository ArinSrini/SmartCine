"""HTTP API + pages. The product is the chat assistant; each recommended movie opens a
dedicated movie page (/movie/<id>)."""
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
    return request.cookies.get("sc_uid") or request.headers.get("X-User") or "anon"


@bp.after_app_request
def ensure_cookie(resp):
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
    res = sc()["engine"].recommend(user, it, k=it.count if it.count != 20 else 12, exclude=shown,
                                   diversity=diversity, rerank=rerank)
    items = [card(r) for r in res["items"]]
    summary = describe(it)
    return jsonify(answer=_compose(it, items, summary, user), items=items, understood=_chips(it),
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
    c += ["Like " + s["title"] for s in it.seeds] + ["#" + k["name"] for k in it.keywords]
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


# ------------------------------------------------------------------ research lab
@bp.get("/api/lab")
def lab_data():
    res_path = ROOT / "docs" / "results.json"
    meta_path = ROOT / "models" / "cf_meta.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else None
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
    _, post = sc()["engine"].thompson_weights(uid(), sample=False)
    return jsonify(results=results, meta=meta, bandit=post, prior=sc()["engine"].prior,
                   catalogue=sc()["catalog"].size(), cf_items=sc()["cf"].n if sc()["cf"].ok else 0,
                   embedder=sc()["embedder"].model_name if sc()["embedder"].available else None)
