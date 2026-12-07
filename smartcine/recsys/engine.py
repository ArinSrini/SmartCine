"""SmartCine v2 hybrid recommendation engine.

Pipeline (per request):
 1. User model  - implicit feedback (likes, My List, dislikes) + conversational seeds,
                  turned into a weighted history with exponential time decay.
 2. Candidates  - live TMDB (discover with structured filters, trending, recommendations of
                  liked/seed titles) + EASE / PureSVD neighbours + semantic search over the
                  locally cached catalogue.
 3. Channels    - ease, svd (CF factors; CB2CF bridge for movies with no interaction data),
                  semantic (bge embeddings, user profile and query), lexical (TF-IDF word soup
                  - the original SmartCine method), tmdb (crowd co-occurrence), quality
                  (Bayesian weighted rating x freshness), explore (serendipity).
 4. Fusion      - weighted Reciprocal Rank Fusion; weights = offline-tuned priors x per-user
                  Thompson samples from Beta posteriors updated by feedback (online learning).
 5. Re-ranking  - fast greedy DPP for diversity (or Steck calibration).
 6. Explanation - exact additive EASE attribution ("because you liked X"), shared people,
                  Jaccard overlap of genres/keywords, matched constraints, channel shares.
"""
import logging
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..nlp import Intent
from ..text import lexical_soup, squash
from ..tmdb import GENRE_IDS, LANGUAGES, normalize, side_items
from . import algorithms as A

log = logging.getLogger(__name__)

ARMS = ["ease", "svd", "semantic", "query", "plot", "lexical", "tmdb", "quality", "explore"]
PRIOR_WEIGHTS = {"ease": 1.0, "svd": 0.5, "semantic": 0.5, "query": 1.0, "plot": 1.0, "lexical": 0.35,
                 "tmdb": 0.35, "quality": 0.3, "explore": 0.1}
RELEVANCE = ("ease", "svd", "semantic", "query", "plot", "lexical", "tmdb")
FEEDBACK_W = {"like": 1.0, "list": 0.7, "seen": 0.4, "dislike": -1.0}
HALF_LIFE_DAYS = 30.0
# mood / theme words -> richer descriptions for the semantic query channel
MOOD_EXPANSIONS = {
    "mind-bending": "mind-bending psychological puzzle with plot twists, unreliable reality, nonlinear timeline",
    "mind bending": "mind-bending psychological puzzle with plot twists, unreliable reality, nonlinear timeline",
    "feel good": "uplifting heartwarming feel-good story, friendship, humour, happy ending",
    "feel-good": "uplifting heartwarming feel-good story, friendship, humour, happy ending",
    "dark": "dark, gritty, bleak, morally complex", "gritty": "gritty, raw, violent, realistic crime",
    "heartwarming": "heartwarming, emotional, family, kindness", "uplifting": "uplifting, inspiring, hopeful",
    "inspiring": "inspiring true story of perseverance and triumph", "intense": "intense, suspenseful, high stakes",
    "slow burn": "slow-burn, atmospheric, character-driven tension", "quirky": "quirky, offbeat, whimsical comedy",
    "cerebral": "cerebral, philosophical, thought-provoking ideas", "epic": "epic scale, grand spectacle, sweeping saga",
    "heist": "heist, elaborate robbery plan, crew of thieves", "time travel": "time travel, paradox, alternate timelines",
    "space": "space exploration, astronauts, spaceship, other planets",
}


class Engine:
    def __init__(self, tmdb, store, catalog, cf, embedder, cfg):
        self.tmdb, self.store, self.catalog, self.cf, self.embedder, self.cfg = tmdb, store, catalog, cf, embedder, cfg
        self.pool = ThreadPoolExecutor(12)
        meta_w, self.lang_counts = {}, {}
        try:
            import json
            meta = json.loads((cfg.MODEL_DIR / "cf_meta.json").read_text())
            meta_w, self.lang_counts = meta.get("fusion_weights", {}), meta.get("lang_counts", {})
        except Exception:  # noqa: BLE001
            pass
        self.prior = dict(PRIOR_WEIGHTS)
        if meta_w:
            # offline-tuned relative weights for the warm channels
            self.prior.update({k: float(v) for k, v in meta_w.items() if k in self.prior and v > 0})

    # ================================================================ user model
    def user_history(self, user, extra_seeds=()):
        now = time.time()
        hist = {}
        for f in self.store.feedback(user):
            w = FEEDBACK_W.get(f["kind"], 0) * f["signal"]
            decay = 0.5 ** ((now - f["ts"]) / 86400 / HALF_LIFE_DAYS)
            hist[f["movie_id"]] = hist.get(f["movie_id"], 0) + w * max(decay, 0.25)
        for s in extra_seeds:
            hist[s] = hist.get(s, 0) + 1.5
        return hist

    def thompson_weights(self, user, sample=True):
        st = self.store.bandit_state(user)
        out, post = {}, {}
        for a in ARMS:
            al, be = st.get(a, (1.0, 1.0))
            mean = al / (al + be)
            draw = np.random.beta(al, be) if sample else mean
            post[a] = {"alpha": al, "beta": be, "mean": mean}
            out[a] = self.prior[a] * (0.5 + draw)  # neutral prior (mean .5) leaves weights unchanged
        return out, post

    def cf_user_vector(self, hist):
        """User vector in PureSVD space. Warm titles use their learned factors; titles the CF
        model never saw (e.g. released after the training data) use CB2CF-predicted factors."""
        if not self.cf.ok:
            return None, (np.array([], int), np.array([]))
        pos = {m: w for m, w in hist.items() if w > 0}
        hidx, hw = self.cf.history(pos)
        p = self.cf.user_factor(hidx, hw) if len(hidx) else None
        # Confidence-aware bridge: only trust CB2CF for languages that were well represented when
        # it was trained (MovieLens is mostly English); otherwise it is out-of-distribution.
        cold = [(m, w) for m, w in pos.items() if not self.cf.known(m) and self.catalog.vec(m) is not None
                and self.bridge_reliable(self.catalog.recs.get(m, {}).get("lang"))]
        if cold:
            F = self.catalog.features([m for m, _ in cold])
            qc = (self.cf.bridge(F) * np.array([w for _, w in cold], np.float32)[:, None]).sum(0)
            p = qc if p is None else p + qc
        return p, (hidx, hw)

    def bridge_reliable(self, lang):
        return self.lang_counts.get(lang or "", 0) >= 150 if self.lang_counts else lang == "en"

    def seed_language(self, it, hist):
        """Dominant original language of the seeds / liked titles (for a soft same-language prior)."""
        ids = [s["id"] for s in it.seeds] or [m for m, w in hist.items() if w > 0]
        langs = [(self.catalog.recs.get(m) or self.store.get_movie(m) or {}).get("lang") for m in ids]
        langs = [l for l in langs if l]
        if not langs:
            return None
        top = max(set(langs), key=langs.count)
        return top if langs.count(top) / len(langs) >= 0.6 else None

    # ================================================================ data access
    def details(self, mid, embed=True, side=True):
        m = self.tmdb.movie(mid)
        if not m:
            return None
        rec = normalize(m, self.cfg.TMDB_REGION)
        if embed:
            self.catalog.ensure([rec], inline=1)
        if side:   # also file the movie's "recommendations"/"similar" lists into the catalogue
            self.catalog.ensure(side_items(m), inline=0)
        return rec

    def details_many(self, ids, limit=60, inline=8, side=True):
        """Fetch full records in parallel, then store + embed them in ONE batch: one encoder call
        for the whole set instead of one per movie queued behind the encoder lock."""
        ids = [i for i in ids if i][:limit]
        have = self.store.get_movies(ids)
        need = [i for i in ids if not (have.get(i) or {}).get("detailed")]
        if need:
            got = [r for r in self.pool.map(lambda i: self._safe_details(i, embed=False, side=side), need) if r]
            for rec in got:
                have[rec["id"]] = rec
            self.catalog.ensure(got, inline=inline)
        return have

    def _safe_details(self, mid, embed=True, side=True):
        try:
            return self.details(mid, embed=embed, side=side)
        except Exception as e:  # noqa: BLE001
            log.debug("details %s failed: %s", mid, e)
            return None

    def _ingest(self, payload):
        recs = [normalize(r, self.cfg.TMDB_REGION) for r in ((payload or {}).get("results") or [])]
        recs = [r for r in recs if r and r.get("poster_path")]
        self.catalog.ensure(recs, inline=0)
        return [r["id"] for r in recs]

    # ================================================================ candidate generation
    def discover_params(self, it: Intent, page=1):
        today = time.strftime("%Y-%m-%d")
        p = {"page": page, "sort_by": "popularity.desc", "vote_count.gte": 20}
        if it.genres:  # OR: TMDB genre tags are sparse ("family drama" may be tagged Family + Romance)
            p["with_genres"] = "|".join(str(GENRE_IDS[g.lower()]) for g in it.genres if g.lower() in GENRE_IDS)
        if it.exclude_genres:
            p["without_genres"] = ",".join(str(GENRE_IDS[g.lower()]) for g in it.exclude_genres if g.lower() in GENRE_IDS)
        if it.languages:
            p["with_original_language"] = "|".join(it.languages)
        if it.year_from:
            p["primary_release_date.gte"] = f"{it.year_from}-01-01"
        if it.year_to:
            p["primary_release_date.lte"] = f"{it.year_to}-12-31"
        if it.min_rating:
            p["vote_average.gte"] = it.min_rating
        if it.min_votes:
            p["vote_count.gte"] = it.min_votes
        if it.max_votes:
            p["vote_count.lte"] = it.max_votes
        if it.max_runtime:
            p["with_runtime.lte"] = it.max_runtime
        if it.min_runtime:
            p["with_runtime.gte"] = it.min_runtime
        cast = [str(x["id"]) for x in it.people if x["role"] == "cast"]
        crew = [str(x["id"]) for x in it.people if x["role"] == "crew"]
        if cast:
            p["with_cast"] = ",".join(cast)  # AND: every named actor must appear
        if crew:
            p["with_crew"] = "|".join(crew)
        if it.keywords and not (it.people or it.seeds):
            p["with_keywords"] = "|".join(str(k["id"]) for k in it.keywords)
        if it.sort == "upcoming":
            p["primary_release_date.gte"] = today
            p["vote_count.gte"] = 0
            p["sort_by"] = "popularity.desc"
        elif it.sort == "recent":
            p["primary_release_date.lte"] = today
            p["sort_by"] = "primary_release_date.desc" if not it.languages else "popularity.desc"
            p["vote_count.gte"] = 5
        elif it.sort == "rating":
            p["sort_by"] = "vote_average.desc"
        elif it.sort == "gems":
            p["sort_by"] = "vote_average.desc"
            # concerts, documentaries and TV specials dominate "highest rated with few votes"
            excl = {"99", "10402", "10770"} - {str(GENRE_IDS[g.lower()]) for g in it.genres if g.lower() in GENRE_IDS}
            p["without_genres"] = ",".join(filter(None, [p.get("without_genres", "")] + sorted(excl)))
        if it.people or (it.languages and "en" not in it.languages):
            p["vote_count.gte"] = 0 if it.people else (25 if it.sort == "gems" else min(p["vote_count.gte"], 3))
        return p

    def filmography(self, it: Intent):
        """Exact retrieval for named people: pull each person's complete TMDB filmography and
        intersect them (falls back to the union, ranked by how many of the people appear).
        Returns ({movie_id: n_people_matched}, records)."""
        counts, recs, lead = {}, {}, {}
        jobs = [(p, self.pool.submit(self.tmdb.person_credits, p["id"])) for p in it.people]
        for p, fut in jobs:
            try:
                cr = fut.result(timeout=20) or {}
            except Exception as e:  # noqa: BLE001
                log.warning("filmography %s failed: %s", p["name"], e)
                continue
            rows = (cr.get("crew") or []) if p["role"] == "crew" else (cr.get("cast") or [])
            if p["role"] == "crew":
                rows = [r for r in rows if r.get("job") in ("Director", "Screenplay", "Writer")]
            seen = set()
            for r in rows:
                if r["id"] in seen:
                    continue
                seen.add(r["id"])
                counts[r["id"]] = counts.get(r["id"], 0) + 1
                # billing prominence: lead roles (order 0, 1, ...) beat cameos
                order = r.get("order") if p["role"] == "cast" else 0
                lead[r["id"]] = lead.get(r["id"], 0) + 1 / (1 + (order if order is not None else 10))
                rec = normalize(r, self.cfg.TMDB_REGION)
                if rec and rec.get("poster_path"):
                    recs[r["id"]] = rec
        it.__dict__["_lead"] = {m: v / len(it.people) for m, v in lead.items()}
        return counts, recs

    def candidates(self, it: Intent, hist, pages=3):
        cands, sources = [], {}

        def add(ids, src):
            for i in ids:
                if i not in sources:
                    cands.append(i)
                    sources[i] = set()
                sources[i].add(src)

        it.__dict__["_pm"] = {}   # per-request: movie_id -> number of named people in it
        if it.people:
            counts, frecs = self.filmography(it)
            self.catalog.ensure(list(frecs.values()), inline=0)
            it.__dict__["_pm"] = counts
            need = len(it.people)
            ordered = sorted(frecs, key=lambda m: (-counts[m], -(frecs[m].get("popularity") or 0)))
            full = [frecs[m] for m in ordered if counts[m] >= len(it.people)]
            self.catalog.ensure(full[:40], inline=40)   # embed now so plot words can be matched
            add([m for m in ordered if counts[m] >= need] or ordered, "people")
            add([m for m in ordered if counts[m] < need][:60], "people")
        jobs = []
        if it.has_constraints() or it.seeds:
            if it.has_scope() or (it.has_constraints() and not it.seeds):
                first = (max(1, it.page) - 1) * pages + 1
                for pg in range(first, first + pages):
                    jobs.append(("discover", self.pool.submit(self.tmdb.discover, **self.discover_params(it, pg))))
                if it.keywords and (it.people or it.genres):
                    kit = Intent(**{**it.to_dict(), "people": []})
                    jobs.append(("discover", self.pool.submit(self.tmdb.discover, **{**self.discover_params(kit, 1), "with_keywords": "|".join(str(k["id"]) for k in it.keywords)})))
            for s in it.seeds[:3]:
                jobs.append(("seed", self.pool.submit(self._safe_details_raw, s["id"])))
        liked = [m for m, w in sorted(hist.items(), key=lambda x: -x[1]) if w > 0][:6]
        for m in liked[:4]:
            if m not in {s["id"] for s in it.seeds}:
                jobs.append(("seed", self.pool.submit(self._safe_details_raw, m)))
        if not it.has_constraints() and not it.seeds and not it.text:
            jobs.append(("trending", self.pool.submit(self.tmdb.trending, "week", 1)))
            jobs.append(("trending", self.pool.submit(self.tmdb.trending, "week", 2)))
            jobs.append(("popular", self.pool.submit(self.tmdb.list, "popular", 1, region=self.cfg.TMDB_REGION)))
            jobs.append(("top", self.pool.submit(self.tmdb.list, "top_rated", 1)))
        for kind, fut in jobs:
            try:
                res = fut.result(timeout=20)
            except Exception as e:  # noqa: BLE001
                log.warning("candidate source %s failed: %s", kind, e)
                continue
            if kind == "seed":
                if res:
                    rec = normalize(res, self.cfg.TMDB_REGION)
                    self.catalog.ensure([rec], inline=1)
                    self.catalog.ensure(side_items(res), inline=0)
                    add(rec.get("tmdb_recs", []), "tmdb")
                    add(rec.get("tmdb_similar", [])[:10], "tmdb")
            else:
                add(self._ingest(res), kind)
        # collaborative neighbours (warm items)
        if self.cf.ok and hist:
            p, (hidx, hw) = self.cf_user_vector(hist)
            if len(hidx):
                s = self.cf.ease(hidx, hw)
                s[hidx] = -np.inf
                add([int(self.cf.tmdb_ids[j]) for j in np.argsort(-s)[:150]], "ease")
            elif p is not None:  # only cold titles in the history -> bridge-based CF retrieval (cosine)
                s = (self.cf.Q @ p) / (np.linalg.norm(self.cf.Q, axis=1) + 1e-6)
                add([int(self.cf.tmdb_ids[j]) for j in np.argsort(-s)[:120]], "svd")
        # hybrid retrieval over the local catalogue: lexical (TF-IDF on synopses) + dense (bge)
        if it.text and len(re.findall(r"[a-z]{4,}", it.text.lower())) >= 2:
            add(self.catalog.plot_search(it.text, k=150, restrict=lambda r: self.passes(r, it, strict=False)), "plot")
        q = self.query_vector(it)
        if q is not None:
            add(self.catalog.semantic_search(q, k=200, restrict=lambda r: self.passes(r, it, strict=False)), "semantic")
        prof = self.profile_vector(hist)
        if prof is not None and (it.seeds or not it.has_scope()):
            add(self.catalog.semantic_search(prof, k=150, restrict=lambda r: self.passes(r, it, strict=False)), "semantic")
        return cands, sources

    def _safe_details_raw(self, mid):
        try:
            return self.tmdb.movie(mid)
        except Exception:  # noqa: BLE001
            return None

    # ================================================================ representations
    def query_vector(self, it: Intent):
        if not self.embedder.available:
            return None
        parts = []
        if it.text:
            parts.append(it.text)
        for w in list(it.moods) + [t for t in MOOD_EXPANSIONS if t in (it.raw or "").lower()]:
            parts.append(MOOD_EXPANSIONS.get(w, w))
        if not parts:
            return None
        if it.genres:
            parts.append(" ".join(it.genres))
        v = self.embedder.encode([" ".join(parts)], query=True)
        return None if v is None else v[0]

    def profile_vector(self, hist):
        pos = [(m, w) for m, w in hist.items() if w > 0 and self.catalog.vec(m) is not None]
        neg = [(m, -w) for m, w in hist.items() if w < 0 and self.catalog.vec(m) is not None]
        if not pos:
            return None
        v = sum(w * self.catalog.vec(m) for m, w in pos) / sum(w for _, w in pos)
        if neg:  # Rocchio relevance feedback
            v = v - 0.35 * sum(w * self.catalog.vec(m) for m, w in neg) / sum(w for _, w in neg)
        return v / (np.linalg.norm(v) + 1e-9)

    def profile_soup(self, hist, it: Intent):
        toks = []
        recs = self.store.get_movies([m for m, w in hist.items() if w > 0])
        for r in recs.values():
            toks.append(lexical_soup(r))
        for p in it.people:
            toks += [squash(p["name"])] * 3
        for g in it.genres:
            toks += [squash(g)] * 2
        for k in it.keywords:
            toks.append(squash(k["name"]))
        for s in it.seeds:
            r = self.store.get_movie(s["id"])
            if r:
                toks += [lexical_soup(r)] * 2
        return " ".join(toks)

    # ================================================================ filtering
    @staticmethod
    def passes(r, it: Intent, strict=True):
        if not r:
            return False
        if it.languages and r.get("lang") not in it.languages:
            return False
        y = r.get("year")
        if it.year_from and (not y or y < it.year_from):
            return False
        if it.year_to and (not y or y > it.year_to):
            return False
        g = set(r.get("genres") or [])
        if it.exclude_genres and g & set(it.exclude_genres):
            return False
        if strict and it.genres and not it.people and not set(it.genres) & g:
            return False
        if it.min_rating and (r.get("vote_average") or 0) < it.min_rating - (0 if strict else 0.3):
            return False
        if it.max_votes and (r.get("vote_count") or 0) > it.max_votes:
            return False
        # default credibility floor: skip near-unknown titles unless the user asked for people,
        # new/upcoming releases or hidden gems (TMDB ratings from <40 votes are noise)
        regional = bool(it.languages) and "en" not in it.languages
        floor = it.min_votes or (3 if regional or (it.year_to and it.year_to < 2005) else 40)
        if strict and not (it.people or it.sort in ("upcoming", "recent", "gems") or it.max_votes) \
                and (r.get("vote_count") or 0) < floor:
            return False
        if it.sort == "gems" and (r.get("vote_count") or 0) < (25 if regional else (it.min_votes or 100)):
            return False
        if it.max_runtime and r.get("runtime") and r["runtime"] > it.max_runtime:
            return False
        if it.min_runtime and r.get("runtime") and r["runtime"] < it.min_runtime:
            return False
        today = time.strftime("%Y-%m-%d")
        if it.sort == "upcoming":
            if (r.get("release_date") or "9999") < today:
                return False
        elif not r.get("release_date") or r["release_date"] > today:
            return False  # unreleased titles only when the user asks for upcoming ones
        if it.sort == "gems" and (r.get("release_date") or "") > time.strftime("%Y-%m-%d", time.localtime(time.time() - 120 * 86400)):
            return False  # ratings of very fresh releases have not settled yet
        if it.people and strict and r["id"] not in (getattr(it, "_pm", None) or {}):
            ids = {c["id"] for c in r.get("cast", [])}
            if r.get("detailed") and not any(p["id"] in ids for p in it.people if p["role"] == "cast") \
                    and not any(p["name"] in r.get("directors", []) for p in it.people if p["role"] == "crew"):
                return False
        return bool(r.get("poster_path"))

    # ================================================================ main entry
    def recommend(self, user, it: Intent = None, k=20, exclude=(), diversity=0.75, rerank="dpp",
                  page=0, seed_ids=(), sample=True, explain=True):
        t0 = time.time()
        it = it or Intent()
        hist = self.user_history(user, extra_seeds=[s["id"] for s in it.seeds] + list(seed_ids))
        seen = {m for m, w in hist.items()} | set(exclude)
        cands, sources = self.candidates(it, hist)
        cands = [c for c in cands if c not in seen]
        recs = self.store.get_movies(cands)
        # Collaborative neighbours come from the MovieLens model, not from the local catalogue, so
        # right after a cold start most of them have no record yet and would be dropped. Fetch the
        # strongest missing ones first (parallel, cached), so "movies like X" is right from the start.
        cf_missing = [c for c in cands if c not in recs and sources.get(c, set()) & {"ease", "svd"}][:32]
        if cf_missing:   # embedded too, so the semantic channel can still demote off-topic popular titles
            recs.update(self.details_many(cf_missing, limit=32, inline=32, side=False))
        cands = [c for c in cands if self.passes(recs.get(c), it, strict=False)]
        if not cands:
            return {"items": [], "debug": {"reason": "no candidates", "ms": int((time.time() - t0) * 1000)}}

        # enrich the head of the candidate pool with credits/keywords (cached 7 days)
        recs.update(self.details_many([c for c in cands[:40] if not (recs.get(c) or {}).get("detailed")], limit=40))
        self.catalog.ensure([recs[c] for c in cands[:150] if c in recs and c not in self.catalog.pos],
                            inline=24 if getattr(self.embedder, "static", False) else 8)

        rankings, raw = self.channels(cands, recs, hist, it, sources)
        weights, post = self.thompson_weights(user, sample=sample)
        plot_words = [w for w in re.findall(r"[a-z]{4,}", (it.text or "").lower())]
        if len(plot_words) >= 3:
            # "describe the plot" question: the synopsis match must dominate generic signals
            weights["query"] = weights.get("query", 1.0) * (1 + len(plot_words) / 4)
            weights["plot"] = weights.get("plot", 1.0) * (1 + len(plot_words) / 2)
            for a in ("quality", "tmdb", "semantic", "svd", "ease"):
                weights[a] = weights.get(a, 0) * 0.35
            weights["explore"] = 0.0
        elif not any(w > 0 for w in hist.values()):
            weights["quality"] *= 2.0  # new user: lean on the quality prior until we learn their taste
        if "svd" in rankings and "ease" not in rankings:
            weights["svd"] *= 1.8   # cold seed: the CB2CF bridge is the only collaborative signal
            weights["tmdb"] *= 0.6
        fused, contrib = A.rrf(rankings, weights)
        # soft same-language prior for "like X" / taste-based requests without an explicit language
        slang = None if it.languages else self.seed_language(it, hist)
        if slang and slang != "en":
            for c in fused:
                if (recs.get(c) or {}).get("lang") == slang:
                    fused[c] *= 1.35
        pm = getattr(it, "_pm", None) or {}
        lead = getattr(it, "_lead", None) or {}
        if it.people:   # films with *all* the named people (in lead roles) float to the top
            for c in fused:
                fused[c] *= 1 + 4.0 * pm.get(c, 0) / len(it.people) + 1.5 * lead.get(c, 0)
        words = [w for w in re.findall(r"[a-z]{4,}", (it.text or "").lower())]
        text_match = {}
        if words:       # plot words from the question found in the synopsis / themes / title
            for c in fused:
                r = recs.get(c) or self.catalog.recs.get(c) or {}
                blob = " ".join([r.get("overview") or "", r.get("tagline") or "", r.get("title") or "",
                                 " ".join(r.get("keywords") or [])]).lower()
                hit = sum(1 for w in words if re.search(rf"\b{w[:-1] if w.endswith('s') else w}", blob))
                tm = hit / len(words)
                text_match[c] = tm
                fused[c] *= 1 + (3.0 if len(words) >= 3 else 1.5) * tm
        if it.genres:
            for c in fused:
                g = set((recs.get(c) or {}).get("genres") or [])
                fused[c] *= 1 + 0.5 * len(g & set(it.genres)) / len(it.genres)
        order = sorted(fused, key=fused.get, reverse=True)
        # second pass: details for the fused head, then strict constraint filtering
        need = (page + 1) * k + 40
        head = order[: need + 20]
        recs.update(self.details_many([c for c in head if not (recs.get(c) or {}).get("detailed")], limit=40))
        strict = [c for c in order if self.passes(recs.get(c), it, strict=True)]
        order = strict if len(strict) >= min(k, len(order)) // 2 else order
        start = page * k
        pool = order[: start + max(60, 3 * k)]
        if rerank == "dpp" and len(pool) > 2:
            E = self.catalog.vecs(pool)
            q = np.array([fused[c] for c in pool])
            sel = A.dpp_greedy(q, E, len(pool), theta=float(diversity))
            pool = [pool[j] for j in sel]
        elif rerank == "mmr" and len(pool) > 2:
            sel = A.mmr(np.array([fused[c] for c in pool]), self.catalog.vecs(pool), len(pool), lam=float(diversity))
            pool = [pool[j] for j in sel]
        elif rerank == "calibrated" and hist:
            target = self._genre_dist([m for m, w in hist.items() if w > 0])
            sel = A.calibrate([(c, fused[c]) for c in pool], lambda m: (recs.get(m) or {}).get("genres"), target, len(pool), lam=1 - float(diversity))
            pool = sel
        chosen = pool[start:start + k]
        items = []
        for c in chosen:
            r = dict(recs.get(c) or self.store.get_movie(c) or {})
            if not r:
                continue
            share = contrib.get(c, {})
            tot = sum(share.values()) or 1
            r["channels"] = {a: round(v / tot, 3) for a, v in sorted(share.items(), key=lambda x: -x[1])}
            r["score"] = round(fused[c], 5)
            if it.people:
                r["people_match"] = pm.get(c, 0)
            if c in text_match:
                r["text_match"] = round(text_match[c], 2)
            if explain:
                r["reasons"] = self.explain(c, r, hist, it, raw)
            items.append(r)
        self.store.log_impressions(user, [(r["id"], r["channels"]) for r in items])
        return {"items": items, "debug": {
            "ms": int((time.time() - t0) * 1000), "candidates": len(cands), "channels": {a: len(v) for a, v in rankings.items()},
            "weights": {a: round(w, 3) for a, w in weights.items()}, "posterior": post, "history": len(hist),
            "has_more": len(order) > start + k}}

    # ================================================================ scoring channels
    def channels(self, cands, recs, hist, it, sources):
        R, raw = {}, {}
        n = len(cands)
        idx = {c: i for i, c in enumerate(cands)}

        def rank(name, scores, mask=None, depth=150):
            s = np.asarray(scores, np.float64).copy()
            if mask is not None:
                s[~mask] = -np.inf
            if not np.isfinite(s).any() or np.nanmax(s[np.isfinite(s)]) <= 0 and name not in ("quality", "explore"):
                return
            o = [cands[j] for j in np.argsort(-s)[:depth] if np.isfinite(s[j])]
            R[name] = o
            raw[name] = {cands[j]: float(s[j]) for j in range(n) if np.isfinite(s[j])}

        pos_hist = {m: w for m, w in hist.items() if w > 0}
        # --- CF: EASE on warm items
        if self.cf.ok and pos_hist:
            p, (hidx, hw) = self.cf_user_vector(pos_hist)
            if len(hidx):
                es = self.cf.ease(hidx, hw)
                sc = np.full(n, -np.inf)
                for c in cands:
                    if self.cf.known(c):
                        sc[idx[c]] = es[self.cf.index[c]]
                rank("ease", sc)
            if p is not None:
                # --- CF factors; CB2CF-predicted factors for cold/new candidates
                F = self.catalog.features(cands)
                qhat = self.cf.bridge(F)
                qv = np.vstack([self.cf.Q[self.cf.index[c]] if self.cf.known(c) else qhat[i] for i, c in enumerate(cands)])
                rank("svd", qv @ p)
        # --- semantic: user profile
        prof = self.profile_vector(hist)
        E = self.catalog.vecs(cands)
        if prof is not None:
            rank("semantic", E @ prof)
        # --- semantic: the free-text request
        q = self.query_vector(it)
        if q is not None:
            rank("query", E @ q)
        # --- sparse half of hybrid search: TF-IDF match of the request against synopses
        if it.text and len(re.findall(r"[a-z]{4,}", it.text.lower())) >= 2:
            rank("plot", self.catalog.plot_scores(it.text, cands))
        # --- lexical word soup (original SmartCine CountVectorizer/cosine idea, TF-IDF weighted)
        soup = self.profile_soup(hist, it)
        if soup.strip():
            rank("lexical", self.catalog.lexical_scores(soup, cands))
        # --- TMDB crowd signal + discover order (encodes the user's explicit constraints)
        tm = np.array([2.0 if sources.get(c, set()) & {"tmdb", "people"} else (1.0 if sources.get(c, set()) & {"discover", "trending", "popular"} else 0.0) for c in cands])
        disc_order = {c: i for i, c in enumerate([c for c in cands if sources.get(c, set()) & {"discover", "trending", "popular", "top", "tmdb", "people"}])}
        tm = tm + np.array([1.0 / (1 + disc_order.get(c, 1e6) / 20) for c in cands])
        rank("tmdb", tm)
        # Priors (quality, serendipity) only re-order *within* the relevant set, so a trending but
        # unrelated title can never be fused in just because it is popular.
        rel = set()
        for name in RELEVANCE:
            rel.update(R.get(name, [])[:60])
        relmask = np.array([c in rel for c in cands]) if rel else None
        # --- quality prior: Bayesian weighted rating x freshness x popularity
        va = np.array([(recs.get(c) or {}).get("vote_average") or 0 for c in cands])
        vc = np.array([(recs.get(c) or {}).get("vote_count") or 0 for c in cands])
        pop = np.array([(recs.get(c) or {}).get("popularity") or 0 for c in cands])
        wr = A.weighted_rating(va, vc, C=6.4, m=150)
        yrs = np.array([(recs.get(c) or {}).get("year") or 2000 for c in cands])
        fresh = 1 + (0.25 if it.sort == "recent" else 0.05) * np.clip(yrs - (time.localtime().tm_year - 3), 0, 3)
        qual = wr * fresh + 0.15 * np.log1p(pop)
        if it.sort == "popular":
            qual = np.log1p(pop) + 0.2 * wr
        if it.sort == "upcoming":
            qual = np.log1p(pop)
        if it.sort == "gems":   # great rating, low buzz: penalise popularity instead of rewarding it
            qual = wr - 0.6 * np.log1p(pop)
        rank("quality", qual, mask=relmask if it.sort != "gems" else None)
        # --- exploration / serendipity: decent quality, long-tail, random order
        rnd = np.random.default_rng(int(time.time() // 600))
        tail = (wr >= 6.3) & (vc < np.percentile(vc, 60) + 1)
        rank("explore", np.where(tail, rnd.random(n) + 0.1, -np.inf), mask=relmask)
        return R, raw

    # ================================================================ explanations
    def explain(self, mid, r, hist, it, raw):
        reasons = []
        pos = {m: w for m, w in hist.items() if w > 0}
        liked = self.store.get_movies(list(pos)[:50])
        # 1) exact EASE attribution
        if self.cf.ok and self.cf.known(mid) and pos:
            hidx, hw = self.cf.history(pos)
            contrib = self.cf.ease_contributors(hidx, hw, self.cf.index[mid])
            if contrib and contrib[0][1] > 0:
                src = liked.get(contrib[0][0]) or self.store.get_movie(contrib[0][0])
                if src:
                    reasons.append({"type": "cf", "text": f"Fans of {src['title']} also loved this", "ref": src["id"]})
        # 2) shared people with liked/seed titles or requested people
        people_req = {p["id"]: p for p in it.people}
        cast_ids = {c["id"]: c["name"] for c in r.get("cast", [])}
        for pid, p in people_req.items():
            if pid in cast_ids or p["name"] in r.get("directors", []):
                reasons.append({"type": "match", "text": f"{'Directed by' if p['role'] == 'crew' else 'Stars'} {p['name']}"})
        for lm in list(liked.values())[:30]:
            d = set(lm.get("directors", [])) & set(r.get("directors", []))
            if d:
                reasons.append({"type": "people", "text": f"Same director as {lm['title']} ({next(iter(d))})", "ref": lm["id"]})
                break
            shared = [c["name"] for c in lm.get("cast", [])[:6] if c["id"] in cast_ids]
            if shared:
                reasons.append({"type": "people", "text": f"{shared[0]} also in {lm['title']}", "ref": lm["id"]})
                break
        # 3) content overlap - Jaccard similarity (Eq. 2 of the SmartCine paper)
        best = None
        tags = set(r.get("genres", [])) | set(r.get("keywords", [])[:15])
        for lm in list(liked.values())[:40] + [self.store.get_movie(s["id"]) for s in it.seeds if self.store.get_movie(s["id"])]:
            lt = set(lm.get("genres", [])) | set(lm.get("keywords", [])[:15])
            if tags and lt:
                j = len(tags & lt) / len(tags | lt)
                if not best or j > best[0]:
                    best = (j, lm, sorted(tags & lt, key=lambda x: (x not in r.get("keywords", []), x))[:3])
        if best and best[0] >= 0.12 and best[2]:
            reasons.append({"type": "content", "text": f"Like {best[1]['title']}: " + ", ".join(best[2]), "jaccard": round(best[0], 2), "ref": best[1]["id"]})
        # 4) request constraints satisfied
        if it.languages and r.get("lang") in it.languages:
            reasons.append({"type": "match", "text": f"{LANGUAGES.get(r['lang'], r['lang'])} cinema"})
        g = [x for x in it.genres if x in r.get("genres", [])]
        if g:
            reasons.append({"type": "match", "text": "Matches: " + ", ".join(g)})
        if it.text and raw.get("query", {}).get(mid, 0) > 0.55:
            reasons.append({"type": "semantic", "text": f"Close to “{it.text[:40]}”"})
        # 5) quality / novelty badges
        vc, va = r.get("vote_count") or 0, r.get("vote_average") or 0
        if va >= 7.4 and 40 <= vc < 1500:
            reasons.append({"type": "gem", "text": f"Hidden gem · {va:.1f}★ from {vc:,} votes"})
        elif va >= 8 and vc >= 1500:
            reasons.append({"type": "quality", "text": f"Acclaimed · {va:.1f}★"})
        if r.get("release_date", "") >= time.strftime("%Y-%m-%d"):
            reasons.append({"type": "new", "text": f"Coming {r['release_date']}"})
        elif r.get("year") and r["year"] >= time.localtime().tm_year - 1 and r.get("release_date"):
            reasons.append({"type": "new", "text": "New release"})
        if not self.cf.known(mid) and "svd" in (r.get("channels") or {}) and r["channels"]["svd"] > 0.2:
            reasons.append({"type": "cold", "text": "Predicted for your taste (cold-start bridge)"})
        out, seen = [], set()
        for x in reasons:
            if x["text"] not in seen:
                seen.add(x["text"])
                out.append(x)
        return out[:4]

    def _genre_dist(self, ids):
        d = {}
        for r in self.store.get_movies(ids).values():
            gs = r.get("genres") or ["?"]
            for g in gs:
                d[g] = d.get(g, 0) + 1 / len(gs)
        tot = sum(d.values()) or 1
        return {g: v / tot for g, v in d.items()}

    # ================================================================ online learning
    def feedback(self, user, movie_id, action):
        """Update stored feedback and the Thompson-sampling posteriors of the channels that
        surfaced this movie (credit proportional to each channel's RRF share)."""
        if action in ("like", "dislike", "list", "seen"):
            if action in ("like", "dislike"):
                self.store.remove_feedback(user, movie_id, "dislike" if action == "like" else "like")
            self.store.add_feedback(user, movie_id, 1.0, action)
        elif action in ("unlike", "undislike", "unlist"):
            self.store.remove_feedback(user, movie_id, action[2:])
            return
        elif action == "click":
            pass
        arms = self.store.impression(user, movie_id)
        if not arms:
            return
        reward = {"like": 1.0, "list": 0.8, "click": 0.3, "seen": 0.4, "dislike": 0.0}.get(action)
        if reward is None:
            return
        for a, c in arms.items():
            if a in ARMS:
                self.store.bandit_update(user, a, reward * c, (1 - reward) * c)


def round_or_none(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(x, 3)
