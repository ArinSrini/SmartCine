"""Conversational query understanding for SmartCine.

Turns free text such as
    "dark 90s sci-fi like Inception with Leonardo DiCaprio, no horror, under 2 hours"
into a structured Intent: genres (+/-), languages, year range, rating/runtime bounds,
people (resolved against TMDB with fuzzy matching), seed titles ("like X"), sort hints,
and a residual free-text description that goes to the semantic (embedding) channel.

It is deliberately rule-based + retrieval-backed (no paid LLM needed): lexicons
handle the closed vocabulary, TMDB search + RapidFuzz resolve open-vocabulary
entities (names, titles), and the sentence encoder covers everything else.
"""
import datetime as dt
import re
from dataclasses import asdict, dataclass, field

from rapidfuzz import fuzz

from .tmdb import GENRE_IDS, LANGUAGES

GENRE_LEX = {
    "Action": ["action", "superhero", "superheroes", "fight", "fighting", "martial arts", "explosive", "mass", "masala"],
    "Adventure": ["adventure", "adventurous", "quest", "journey", "expedition"],
    "Animation": ["animation", "animated", "cartoon", "pixar", "anime"],
    "Comedy": ["comedy", "comedies", "funny", "hilarious", "laugh", "humor", "humour", "comic", "rom-com", "romcom", "feel good", "feel-good", "lighthearted", "light-hearted"],
    "Crime": ["crime", "gangster", "gangsters", "mafia", "heist", "cop", "police", "detective story", "mob"],
    "Documentary": ["documentary", "documentaries", "docu", "true story documentary"],
    "Drama": ["drama", "dramas", "emotional", "tearjerker", "tear-jerker", "sad", "moving"],
    "Family": ["family", "kids", "children", "kid-friendly", "family-friendly", "wholesome"],
    "Fantasy": ["fantasy", "magic", "magical", "wizard", "dragons", "mythological", "mythology"],
    "History": ["history", "historical", "period", "period drama", "biopic", "based on history"],
    "Horror": ["horror", "scary", "spooky", "terrifying", "creepy", "ghost", "haunted", "slasher", "zombie", "zombies"],
    "Music": ["musical", "musicals", "music", "concert", "band"],
    "Mystery": ["mystery", "mysteries", "whodunit", "whodunnit", "detective", "investigation", "twist", "twists"],
    "Romance": ["romance", "romantic", "love story", "love stories", "rom-com", "romcom", "date night", "date-night"],
    "Science Fiction": ["sci-fi", "scifi", "sci fi", "science fiction", "space", "futuristic", "dystopian", "cyberpunk", "time travel", "aliens", "alien", "robots", "ai movie"],
    "Thriller": ["thriller", "thrillers", "suspense", "suspenseful", "edge of my seat", "edge-of-your-seat", "tense", "mind-bending", "mind bending", "psychological"],
    "War": ["war", "military", "soldiers", "battle", "ww2", "wwii", "world war"],
    "Western": ["western", "westerns", "cowboy", "cowboys"],
}
# words that colour the semantic query but are not hard filters
MOODS = {"dark", "gritty", "uplifting", "inspiring", "inspirational", "wholesome", "cozy", "cosy", "intense",
         "slow burn", "slow-burn", "quirky", "weird", "trippy", "epic", "realistic", "heartwarming", "brutal",
         "violent", "philosophical", "cerebral", "stylish", "nostalgic", "underrated", "cult"}
LANG_LEX = {
    "ta": ["tamil", "kollywood"], "hi": ["hindi", "bollywood"], "te": ["telugu", "tollywood"],
    "ml": ["malayalam", "mollywood"], "kn": ["kannada", "sandalwood"], "bn": ["bengali"],
    "mr": ["marathi"], "ko": ["korean", "k-movie", "kdrama", "k-drama"], "ja": ["japanese", "anime"],
    "zh": ["chinese", "mandarin"], "cn": ["cantonese", "hong kong"], "fr": ["french"], "es": ["spanish"],
    "de": ["german"], "it": ["italian"], "en": ["english", "hollywood", "american", "british"],
    "tr": ["turkish"], "th": ["thai"], "fa": ["iranian", "persian"], "pa": ["punjabi"],
}
INDIAN = ["hi", "ta", "te", "ml", "kn"]
THEMES = {"heist", "gangster", "mafia", "zombie", "zombies", "ghost", "haunted", "slasher", "time travel", "space",
          "aliens", "alien", "robots", "cyberpunk", "dystopian", "martial arts", "superhero", "mythological",
          "biopic", "period drama", "whodunit", "psychological", "mind-bending", "mind bending", "world war", "cop", "police"}
NEG = r"(?:no|not|without|except|avoid|nothing|exclude|excluding|minus|skip|hate|don'?t want|dont want|anything but)"
STOP = set("""a an the and or of for to in on at by with from about me my i we you some any good great best
movie movies film films flick flicks show shows watch watching want wanna would like love loved enjoy recommend
recommendation recommendations suggest suggestion something anything please can could find give get tonight today
which that this these those is are be was were it its into very really kind type sort genre genres one ones
starring featuring directed director actor actress acted stars star cast also more less than over under
plus new old latest recent top rated rating ratings high highly year years around between before after since
hours hour minutes mins min long short lang language languages film's movie's lot bit few just only
but not too so much way watched seen time night weekend friendly\nplays played playing role character guy girl man woman
where when whose story plot about named called remember forgot title""".split())
NUMWORDS = {"five": 5, "ten": 10, "three": 3, "twenty": 20, "fifteen": 15, "seven": 7}


@dataclass
class Intent:
    raw: str = ""
    kind: str = "recommend"          # recommend | more | reset | greet | help | thanks
    genres: list = field(default_factory=list)
    exclude_genres: list = field(default_factory=list)
    languages: list = field(default_factory=list)
    year_from: int = None
    year_to: int = None
    min_rating: float = None
    min_votes: int = None
    max_votes: int = None
    max_runtime: int = None
    min_runtime: int = None
    people: list = field(default_factory=list)       # {id,name,role,profile}
    seeds: list = field(default_factory=list)        # {id,title,year}
    keywords: list = field(default_factory=list)     # {id,name}
    moods: list = field(default_factory=list)
    text: str = ""                                   # residual description for semantic search
    sort: str = None                                 # recent | upcoming | rating | popular
    count: int = 20
    page: int = 1

    def to_dict(self):
        return asdict(self)

    def has_constraints(self):
        return any([self.genres, self.languages, self.year_from, self.year_to, self.min_rating,
                    self.people, self.keywords, self.max_runtime, self.min_runtime, self.sort])

    def has_scope(self):
        """Constraints that define *what* to retrieve (vs. ones that only filter)."""
        return any([self.genres, self.languages, self.people, self.keywords, self.sort,
                    self.year_from, self.year_to])

    def merge(self, prev):
        """Multi-turn refinement: carry forward previous constraints unless overridden."""
        if not prev:
            return self
        p = Intent(**{k: v for k, v in prev.items() if k in Intent.__dataclass_fields__})
        for f in ("genres", "languages", "people", "seeds", "keywords", "moods"):
            cur = getattr(self, f)
            if cur:
                setattr(p, f, cur if f in ("languages",) else _uniq(getattr(p, f) + cur))
        p.exclude_genres = _uniq([g for g in p.exclude_genres + self.exclude_genres if g not in self.genres])
        p.genres = [g for g in p.genres if g not in self.exclude_genres]
        for f in ("year_from", "year_to", "min_rating", "min_votes", "max_votes", "max_runtime", "min_runtime", "sort"):
            if getattr(self, f) is not None:
                setattr(p, f, getattr(self, f))
        p.text = self.text or p.text
        p.raw, p.kind, p.count = self.raw, self.kind, self.count
        return p


def _uniq(xs):
    out, seen = [], set()
    for x in xs:
        k = x["id"] if isinstance(x, dict) else x
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def _consume(text, pattern, flags=re.I):
    spans = []

    def rep(m):
        spans.append(m)
        return " " * len(m.group(0))
    return re.sub(pattern, rep, text, flags=flags), spans


class QueryParser:
    def __init__(self, tmdb=None):
        self.tmdb = tmdb
        self._phrases = sorted(((p, g) for g, ps in GENRE_LEX.items() for p in ps), key=lambda x: -len(x[0]))
        self._langs = sorted(((p, l) for l, ps in LANG_LEX.items() for p in ps), key=lambda x: -len(x[0]))

    # ------------------------------------------------------------------ public
    def parse(self, message, today=None):
        today = today or dt.date.today()
        it = Intent(raw=message)
        t = " " + message.strip() + " "
        low = t.lower()
        if re.fullmatch(r"\s*(hi|hello|hey|yo|hola|namaste|vanakkam)[!. ]*", low):
            it.kind = "greet"
            return it
        if re.search(r"\b(help|what can you do|how does this work)\b", low) and len(low) < 40:
            it.kind = "help"
            return it
        if re.fullmatch(r"\s*(thanks|thank you|thx|ty|cool|great|nice|awesome)[!. ]*", low):
            it.kind = "thanks"
            return it
        if re.fullmatch(r"\s*(reset|start over|restart|clear|new search)[!. ]*", low):
            it.kind = "reset"
            return it
        if re.fullmatch(r"\s*(more|show more|next|more please|some more|load more|others?)[!. ]*", low):
            it.kind = "more"
            return it
        if low.strip() == "skip":
            it.kind = "more"
            return it

        low = low.replace("’", "'")
        # count
        m = re.search(r"\b(?:top|give me|show me|suggest|recommend)?\s*(\d{1,2}|five|ten|three|seven|fifteen|twenty)\s+(?:movies|films|picks|options|suggestions)\b", low)
        if m:
            n = m.group(1)
            it.count = max(3, min(40, int(n) if n.isdigit() else NUMWORDS[n]))
            low = low.replace(m.group(0), " ")

        # seed titles: "like X", "similar to X"
        low, seeds = self._seeds(low, t)
        it.seeds = seeds

        # negated genres
        for phrase, g in self._phrases:
            pat = rf"\b{NEG}\s+(?:\w+\s+){{0,2}}?{re.escape(phrase)}s?\b"
            low, sp = _consume(low, pat)
            if sp and g not in it.exclude_genres:
                it.exclude_genres.append(g)
        # languages / industries
        if re.search(r"\b(indian|desi|south indian|regional)\b", low):
            south = "south" in low
            it.languages = ["ta", "te", "ml", "kn"] if south else INDIAN[:]
            low = re.sub(r"\b(south indian|indian|desi|regional)\b", " ", low)
        for phrase, lang in self._langs:
            low, sp = _consume(low, rf"\b{re.escape(phrase)}\b")
            if sp:
                if lang not in it.languages:
                    it.languages.append(lang)
                if phrase == "anime" and "Animation" not in it.genres:
                    it.genres.append("Animation")
        # genres (specific themes like 'heist' or 'time travel' are also kept for semantic search)
        themes = []
        for phrase, g in self._phrases:
            low, sp = _consume(low, rf"\b{re.escape(phrase)}s?\b")
            if sp and g not in it.genres and g not in it.exclude_genres:
                it.genres.append(g)
            if sp and phrase in THEMES:
                themes.append(phrase)
        if re.search(r"\b(rom-?com|date night)\b", t.lower()):
            for g in ("Romance", "Comedy"):
                if g not in it.genres:
                    it.genres.append(g)
        # moods (kept for semantic search)
        for mood in sorted(MOODS, key=len, reverse=True):
            if re.search(rf"\b{re.escape(mood)}\b", low):
                it.moods.append(mood)

        low = self._time(low, it, today)
        low = self._quality(low, it)
        low = self._runtime(low, it)

        # people (open vocabulary) + residual text
        low, people = self._people(low, t, it.languages)
        it.people = people
        residual = [w for w in re.findall(r"[a-z0-9'\-]+", low) if w not in STOP and len(w) > 2]
        it.text = " ".join(themes + residual)
        if it.text and self.tmdb is not None and not it.people:
            it.keywords = self._keywords(themes + residual)
        return it

    # ------------------------------------------------------------------ pieces
    def _seeds(self, low, orig):
        seeds = []
        pat = (r"\b(?:movies?|films?|something|anything|stuff|ones?)?\s*(?:like|similar to|such as|in the vein of|"
               r"along the lines of|same vibe as|vibes? of|reminds? me of|as good as)\s+"
               r"([\w:'&\-\.\s]+?)(?=\s+(?:but|with|in|from|and then|that|which|starring|by|without|no|except|set)\b|[,.;!?]|\s*$)")
        for m in list(re.finditer(pat, low, flags=re.I)):
            title = m.group(1).strip(" .'\"")
            if not title or title in ("this", "that", "it", "these", "those", "them") or len(title) < 2:
                continue
            hit = self._resolve_title(title)
            if hit:
                seeds.append(hit)
                low = low.replace(m.group(0), " " * len(m.group(0)), 1)
        return low, seeds

    def _resolve_title(self, title):
        if self.tmdb is None:
            return None
        ym = re.search(r"\b(19|20)\d{2}\b", title)
        year = int(ym.group(0)) if ym else None
        q = re.sub(r"\(?\b(19|20)\d{2}\b\)?", "", title).strip()
        try:
            res = (self.tmdb.search_movie(q, year=year) or {}).get("results") or []
        except Exception:  # noqa: BLE001
            return None
        best, bs = None, 0
        for n, r in enumerate(res[:8]):
            s = max(fuzz.WRatio(q, r.get("title", "")), fuzz.WRatio(q, r.get("original_title", "")))
            s += min(10, (r.get("vote_count") or 0) / 500) - n * 1.5
            if s > bs:
                best, bs = r, s
        if best and bs >= 75:
            return {"id": best["id"], "title": best["title"], "year": (best.get("release_date") or "")[:4]}
        return None

    def _time(self, low, it, today):
        y = today.year
        dec = {"twenties": 1920, "thirties": 1930, "forties": 1940, "fifties": 1950, "sixties": 1960,
               "seventies": 1970, "eighties": 1980, "nineties": 1990}
        m = re.search(r"\b(?:from the |in the |the )?(?:(19|20)?(\d)0)'?s\b", low)
        if m and not re.search(r"\b\d0s?\s*(?:min|minutes)", low):
            base = int((m.group(1) or ("20" if m.group(2) in "012" else "19")) + m.group(2) + "0")
            it.year_from, it.year_to = base, base + 9
            low = low.replace(m.group(0), " ")
        for w, base in dec.items():
            if re.search(rf"\b{w}\b", low):
                it.year_from, it.year_to = base, base + 9
                low = re.sub(rf"\b{w}\b", " ", low)
        m = re.search(r"\bbetween\s+((?:19|20)\d{2})\s+(?:and|to|-)\s+((?:19|20)\d{2})\b", low) or \
            re.search(r"\b((?:19|20)\d{2})\s*(?:-|to|–)\s*((?:19|20)\d{2})\b", low)
        if m:
            it.year_from, it.year_to = sorted([int(m.group(1)), int(m.group(2))])
            low = low.replace(m.group(0), " ")
        m = re.search(r"\b(?:in the |from the |over the )?(?:last|past)\s+(\d{1,2}|two|three|five|ten|few|couple of)\s+years\b", low)
        if m:
            n = {"two": 2, "three": 3, "five": 5, "ten": 10, "few": 3, "couple of": 2}.get(m.group(1)) or int(m.group(1))
            it.year_from = y - n
            low = low.replace(m.group(0), " ")
        if re.search(r"\b(?:last|past) decade\b", low):
            it.year_from = y - 10
            low = re.sub(r"\b(?:last|past) decade\b", " ", low)
        m = re.search(r"\b(?:after|since|post|from|newer than)\s+((?:19|20)\d{2})\b", low)
        if m:
            it.year_from = int(m.group(1)) + (1 if "after" in m.group(0) or "newer" in m.group(0) else 0)
            low = low.replace(m.group(0), " ")
        m = re.search(r"\b(?:before|pre|until|older than|prior to)\s+((?:19|20)\d{2})\b", low)
        if m:
            it.year_to = int(m.group(1)) - (0 if "until" in m.group(0) else 1)
            low = low.replace(m.group(0), " ")
        m = re.search(r"\b(?:in|of|from)?\s*((?:19|20)\d{2})\b", low)
        if m and it.year_from is None and it.year_to is None:
            it.year_from = it.year_to = int(m.group(1))
            low = low.replace(m.group(0), " ")
        if re.search(r"\b(upcoming|coming soon|not (?:yet )?released|unreleased|next month)\b", low):
            it.sort = "upcoming"
            low = re.sub(r"\b(upcoming|coming soon|not (?:yet )?released|unreleased|next month)\b", " ", low)
        elif re.search(r"\b(latest|newest|new releases?|recent(?:ly)?|brand new|just released|this year|in theat(?:er|re)s|now playing|fresh)\b", low):
            it.sort = "recent"
            if it.year_from is None:
                it.year_from = y - 1 if "this year" not in low else y
            low = re.sub(r"\b(latest|newest|new releases?|recent(?:ly)?|brand new|just released|this year|in theat(?:er|re)s|now playing|fresh)\b", " ", low)
        elif re.search(r"\b(last year)\b", low):
            it.year_from = it.year_to = y - 1
        if re.search(r"\b(classic|classics|old school|old-school|golden age|vintage|retro)\b", low):
            if it.year_to is None:
                it.year_to = 1999
            it.min_votes = max(it.min_votes or 0, 500)
            low = re.sub(r"\b(classic|classics|old school|old-school|golden age|vintage|retro)\b", " ", low)
        return low

    def _quality(self, low, it):
        m = re.search(r"\b(?:rated|rating|imdb|score|scored)?\s*(?:above|over|at least|more than|greater than|>=?|min(?:imum)?)\s*(\d(?:\.\d)?)\b(?:\s*(?:/10|stars?|\+|rating))?", low) \
            or re.search(r"\b(\d(?:\.\d)?)\s*(?:\+|/10\s*\+|\s*stars? (?:and|or) (?:above|up))", low)
        if m:
            v = float(m.group(1))
            if 1 <= v <= 10:
                it.min_rating = v
                it.min_votes = max(it.min_votes or 0, 50)
                low = low.replace(m.group(0), " ")
        if re.search(r"\b(hidden gems?|underrated|under-rated|lesser[- ]known|obscure|under the radar|indie)\b", low):
            it.min_rating = max(it.min_rating or 0, 6.8)
            it.min_votes, it.max_votes = 100, 3000
            it.sort = it.sort or "gems"
            low = re.sub(r"\b(hidden gems?|underrated|under-rated|lesser[- ]known|obscure|under the radar|indie)\b", " ", low)
        if re.search(r"\b(highly rated|top rated|top-rated|best|greatest|acclaimed|critically acclaimed|award[- ]winning|masterpieces?|must[- ]watch|all[- ]time)\b", low):
            it.min_rating = max(it.min_rating or 0, 7.0)
            it.min_votes = max(it.min_votes or 0, 300)
            it.sort = it.sort or "rating"
            low = re.sub(r"\b(highly rated|top rated|top-rated|best|greatest|acclaimed|critically acclaimed|award[- ]winning|masterpieces?|must[- ]watch|all[- ]time)\b", " ", low)
        if re.search(r"\b(popular|blockbusters?|trending|hits?|mainstream|crowd[- ]pleasers?)\b", low):
            it.sort = it.sort or "popular"
            low = re.sub(r"\b(popular|blockbusters?|trending|hits?|mainstream|crowd[- ]pleasers?)\b", " ", low)
        return low

    def _runtime(self, low, it):
        m = re.search(r"\b(?:under|less than|shorter than|below|within|max(?:imum)?|<)\s*(\d+(?:\.\d)?)\s*(h|hr|hrs|hours?|m|mins?|minutes?)\b", low)
        if m:
            v = float(m.group(1))
            it.max_runtime = int(v * 60) if m.group(2).startswith("h") else int(v)
            low = low.replace(m.group(0), " ")
        m = re.search(r"\b(?:over|more than|longer than|at least)\s*(\d+(?:\.\d)?)\s*(h|hr|hrs|hours?|m|mins?|minutes?)\b", low)
        if m:
            v = float(m.group(1))
            it.min_runtime = int(v * 60) if m.group(2).startswith("h") else int(v)
            low = low.replace(m.group(0), " ")
        if re.search(r"\b(short|quick watch|quick one)\b", low) and it.max_runtime is None:
            it.max_runtime = 100
            low = re.sub(r"\b(short|quick watch|quick one)\b", " ", low)
        return low

    def _people(self, low, orig, languages=()):
        """Resolve every actor/director mentioned (lowercase input, typos and mononyms like
        'jayaram' or 'nagarjuna' are fine). All candidate spans are looked up in parallel, then
        chosen greedily longest-first so 'kamal haasan jayaram' -> Kamal Haasan + Jayaram."""
        if self.tmdb is None:
            return low, []
        from concurrent.futures import ThreadPoolExecutor
        role_hint = {}
        for m in re.finditer(r"\b(?:directed by|director|by|from director)\s+([a-z][a-z.'\- ]{2,40}?)(?=\s+(?:film|movie|and|with|in|from)\b|[,.;!?]|\s*$)", low):
            role_hint[m.group(1).strip()] = "crew"
        chunks = re.split(r"[,;/&]|\band\b|\bor\b|\bwith\b|\bstarring\b|\bfeaturing\b|\bby\b|\bdirected\b|\bdirector\b|\bactor\b|\bactress\b|\bfrom\b|\bin\b|\bmovies?\b|\bfilms?\b|\bof\b", low)
        chunk_words = []
        for ch in chunks:
            words = [w for w in re.findall(r"[a-z][a-z.'\-]*", ch) if w not in STOP and w not in MOODS and w not in GENRE_IDS]
            if words:
                chunk_words.append(words)
        spans = {" ".join(ws[i:i + n]) for ws in chunk_words for n in (3, 2, 1) for i in range(len(ws) - n + 1)}
        spans = [x for x in spans if len(x) >= 3]
        with ThreadPoolExecutor(8) as ex:
            resolved = dict(zip(spans, ex.map(lambda x: self._resolve_person(x, role_hint.get(x), languages), spans)))
        people = []
        for ws in chunk_words:
            i = 0
            while i < len(ws):
                for n in (3, 2, 1):
                    span = " ".join(ws[i:i + n])
                    p = resolved.get(span) if len(ws[i:i + n]) == n else None
                    if p:
                        if p["id"] not in {x["id"] for x in people}:
                            people.append(p)
                        low = re.sub(rf"\b{re.escape(span)}\b", " ", low)
                        i += n
                        break
                else:
                    i += 1
        return low, people

    def _resolve_person(self, name, role=None, languages=()):
        """Typo-tolerant person resolution: strict edit-distance similarity on the full name, or an
        exact match on one of its tokens for mononyms ('nagarjuna' -> Nagarjuna Akkineni), plus a
        popularity prior and a bonus when the person is known for films in the requested language."""
        def search(q):
            try:
                return (self.tmdb.search_person(q) or {}).get("results") or []
            except Exception:  # noqa: BLE001
                return []
        toks = name.split()
        if len(toks) == 1 and len(name) < 4:
            return None
        cands = {r["id"]: r for r in search(name)[:8]}
        if len(toks) > 1 and (not cands or max(r.get("popularity") or 0 for r in cands.values()) < 1.5):
            for tok in toks:
                if len(tok) >= 4:
                    cands.update({r["id"]: r for r in search(tok)[:10]})
        best, bs = None, 0
        for r in cands.values():
            dept = r.get("known_for_department") or "Acting"
            if dept not in ("Acting", "Directing", "Writing"):
                continue
            nm = r["name"].lower()
            pop = r.get("popularity") or 0
            langs = {k.get("original_language") for k in r.get("known_for") or []}
            in_lang = bool(languages) and bool(langs & set(languages))
            if len(toks) == 1:
                if nm == name:
                    sim = 100
                elif name in re.split(r"[ .\-]", nm):
                    sim = 94
                else:
                    sim = fuzz.ratio(name, nm)
                if sim == 100:          # exact full-name match ('jayaram' -> Jayaram)
                    if pop < 0.3 and not in_lang:
                        continue
                elif sim < 90 or not (in_lang or pop >= 1.2):  # token / fuzzy match needs more evidence
                    continue
            else:
                sim = max(fuzz.ratio(name, nm), fuzz.token_sort_ratio(name, nm))
                # near-unknown people need a (near) exact name, otherwise prefer splitting the span
                if sim < 82 or (pop < 0.5 and sim < 95 and not in_lang):
                    continue
            s = sim + min(12, pop * 2) + (6 if in_lang else 0)
            if s > bs:
                best, bs = r, s
        if not best:
            return None
        dept = best.get("known_for_department") or "Acting"
        return {"id": best["id"], "name": best["name"], "profile": best.get("profile_path"),
                "role": role or ("crew" if dept in ("Directing", "Writing") else "cast"), "dept": dept}

    def _keywords(self, words):
        """Map residual content words to TMDB keyword ids (e.g. 'heist', 'time travel')."""
        out = []
        cand = [" ".join(words[i:i + 2]) for i in range(len(words) - 1)] + words
        for c in cand[:6]:
            if c in MOODS:
                continue
            try:
                res = (self.tmdb.search_keyword(c) or {}).get("results") or []
            except Exception:  # noqa: BLE001
                continue
            exact = [r for r in res if r["name"].lower() == c]
            if exact:
                out.append({"id": exact[0]["id"], "name": exact[0]["name"]})
            if len(out) >= 3:
                break
        return out


def describe(it):
    """Human-readable summary of what the parser understood."""
    bits = []
    if it.sort == "gems":
        bits.append("hidden gems")
    if it.languages:
        bits.append(" / ".join(LANGUAGES.get(l, l) for l in it.languages[:4]) + (" +" if len(it.languages) > 4 else ""))
    if it.genres:
        bits.append(" + ".join(g.lower() for g in it.genres))
    noun = "movies"
    s = " ".join(bits + [noun]) if bits else "movies"
    if it.people:
        cast = [p["name"] for p in it.people if p["role"] == "cast"]
        crew = [p["name"] for p in it.people if p["role"] == "crew"]
        if cast:
            s += " starring " + " & ".join(cast)
        if crew:
            s += " by " + " & ".join(crew)
    if it.seeds:
        s += " like " + ", ".join(x["title"] for x in it.seeds)
    if it.year_from and it.year_to and it.year_from == it.year_to:
        s += f" from {it.year_from}"
    elif it.year_from and it.year_to:
        s += f" from {it.year_from}–{it.year_to}"
    elif it.year_from:
        s += f" released since {it.year_from}"
    elif it.year_to:
        s += f" released up to {it.year_to}"
    if it.min_rating:
        s += f" rated {it.min_rating:g}+"
    if it.max_runtime:
        s += f" under {it.max_runtime} min"
    if it.exclude_genres:
        s += " (no " + ", ".join(g.lower() for g in it.exclude_genres) + ")"
    if it.sort == "upcoming":
        s = "upcoming " + s
    elif it.sort == "recent":
        s = "recent " + s
    return s
