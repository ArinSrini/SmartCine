"""Text views of a movie record used by the lexical and semantic channels."""
import re

from .tmdb import LANGUAGES


def squash(s):
    return re.sub(r"[^0-9a-z\u0080-￿]", "", s.lower())


def lexical_soup(m):
    """The 'word soup' from the original SmartCine paper (genres + keywords + cast + director),
    with multi-word names squashed into single tokens so 'Robert De Niro' != 'Robert Downey Jr.'.
    Fields are repeated to weight them (director x2, genres x2)."""
    toks = []
    toks += [squash(g) for g in m.get("genres", [])] * 2
    toks += [squash(k) for k in m.get("keywords", [])[:15]]
    toks += [squash(c["name"]) for c in m.get("cast", [])[:5]]
    toks += [squash(d) for d in m.get("directors", [])] * 2
    toks += [squash(w) for w in m.get("writers", [])[:2]]
    toks += [squash(c) for c in m.get("composer", [])]
    if m.get("lang"):
        toks.append("lang" + m["lang"])
    return " ".join(t for t in toks if t)


def semantic_doc(m):
    """Natural-language document for the sentence-embedding channel."""
    parts = [f"{m.get('title', '')}" + (f" ({m['year']})" if m.get("year") else "") + "."]
    if m.get("genres"):
        parts.append("Genres: " + ", ".join(m["genres"]) + ".")
    if m.get("lang"):
        parts.append(f"Language: {LANGUAGES.get(m['lang'], m['lang'])}.")
    if m.get("directors"):
        parts.append("Directed by " + ", ".join(m["directors"][:2]) + ".")
    if m.get("cast"):
        parts.append("Starring " + ", ".join(c["name"] for c in m["cast"][:3]) + ".")
    if m.get("keywords"):
        parts.append("Themes: " + ", ".join(m["keywords"][:8]) + ".")
    ov = m.get("overview") or ""
    if len(ov) > 320:  # keep documents short (~120 tokens): encoding cost grows super-linearly
        ov = ov[:320].rsplit(" ", 1)[0] + "…"
    if ov:
        parts.append(ov)
    return " ".join(parts)
