# SmartCine v2 🎬

**A conversational, research-grade hybrid movie recommender.** The chat is the product: a
minimalist, Perplexity-style assistant. Every movie it suggests opens a full movie page with plot,
cast, trailers, budget/revenue and where to watch in India.
Ask in plain words: *"Tamil thrillers with Vijay Sethupathi"*, *"something like Interstellar but under
2 hours"*, *"feel-good Malayalam movies rated 7+"*, *"upcoming Telugu action"*. SmartCine retrieves
live from TMDB and ranks with a fusion of eight signals: collaborative, cold-start, semantic, lexical,
crowd, quality, serendipity and your own words. It re-ranks for diversity and explains every pick.

Built by Arindham Srinivasan & Anirudh Narayanan (VIT Chennai). It extends the authors' ICSCSS 2025 paper
*"Enhancing Movie Recommendations: A Comparative Study of Filtering Techniques"*
(doi:10.1109/ICSCSS64956.2025.11501030). See [`docs/RESEARCH.md`](docs/RESEARCH.md) and
[`docs/EVALUATION.md`](docs/EVALUATION.md).

## What's new in v2

| | v1 (2024) | v2 |
|---|---|---|
| Data | 1+ GB of Kaggle CSVs in the repo (first 10k movies, up to 2017) | **Live TMDB API** + local SQLite cache: every new release, every language, repo ≈ 10 MB |
| Content model | CountVectorizer on a word soup, full 10k×10k cosine per request | Word soup kept as a TF-IDF channel **+ bge-small sentence embeddings** |
| Collaborative | SVD only in an evaluation notebook | **EASE<sup>R</sup> + PureSVD** trained on MovieLens-25M (12M interactions), served in ms |
| Cold start | – | **CB2CF bridge** (content → CF space) for brand-new movies + onboarding picker |
| Hybrid | – | **RRF fusion with per-user Thompson-sampling weights** (learns from 👍/➕/👎) |
| Diversity | – | **DPP / MMR / calibrated** re-ranking + relevance↔discovery slider |
| Chat | 4 fixed questions | **Free-text NLU**: genres, moods, languages, eras, ratings, runtime, negation, people (typo-tolerant), "like X", "more", follow-up refinements |
| UI | Single form | **Perplexity-style chat** (threads, answer + picks + related follow-ups, light/dark) and **movie pages** (title art, trailers, cast, where to stream/rent/buy in India, budget/revenue, studios, "why recommended", more like this) |
| Research | Notebook | Reproducible **strong-generalisation evaluation** + `/lab` dashboard |

## Quick start (macOS / Linux / Windows)

```bash
cd "Movie Chatbot"
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # then paste your free TMDB "API Read Access Token"
python app.py               # → http://127.0.0.1:5000
```

* Get a token at https://www.themoviedb.org/settings/api (free; use the *API Read Access Token*).
* The first start downloads the 65 MB sentence-embedding model once (into `~/.cache/smartcine`, not the repo).
* The app syncs this week's trending, new, upcoming and regional lists into `instance/smartcine.db` in the
  background. `flask --app app sync` pulls a bigger catalogue.
* **Recommended once:** `flask --app app sync --deep` downloads the *complete* Tamil, Telugu, Malayalam,
  Hindi, Kannada, Bengali and Marathi catalogues since 1950 plus ~13k well-known English films (≈ 48k
  movies) and indexes their synopses, so plot questions like *"the Malayalam movie where a mimicry
  artist helps a man take revenge"* can be answered. About 10–20 minutes the first time, all local.

## How questions are answered

| Question type | Example | How SmartCine retrieves it |
|---|---|---|
| People | *90s Telugu Nagarjuna Tabu family drama* | each person's complete TMDB filmography, intersected; lead roles outrank cameos |
| Plot / "which movie is…" | *Malayalam film about a photo studio owner who vows not to wear slippers* | hybrid search over synopses: TF-IDF (exact rare words) + bge embeddings (meaning) |
| Taste / mood | *feel-good Malayalam movies rated 7+* | TMDB discover with filters, ranked by the hybrid recommender |
| "Like X" | *something like Interstellar but under 2 hours* | EASE / PureSVD neighbours (CB2CF bridge for post-2019 or unseen films) + semantic similarity |

If nothing satisfies every constraint, the softest one (genre → rating → runtime → years) is relaxed and
the answer says so.
* Movie pages live at `/movie/<tmdb id>`. The research dashboard is at http://127.0.0.1:5000/lab

## How it works

```
 user text ─► NLU (nlp.py) ─► Intent{genres, langs, years, people, seeds, text…}
                                  │
       ┌──────────────── candidate retrieval ─────────────────┐
       │ TMDB discover/trending/recs · EASE neighbours ·       │
       │ semantic search over cached catalogue                 │
       └──────────────────────────┬───────────────────────────┘
   8 channels: EASE · PureSVD/CB2CF · taste-emb · query-emb · TF-IDF soup · TMDB crowd · quality · explore
                                  │  weighted RRF (Thompson-sampled weights per user)
                                  ▼
                 DPP diversity re-rank ─► explanations ─► UI
                                  ▲
           👍 / ➕ / 👎 ──► feedback table + Beta posteriors (online learning)
```

## Repository layout

```
app.py                     Flask entry point (+ `flask --app app sync`)
smartcine/
  config.py  db.py         settings (.env) and SQLite backend (cache, catalogue, feedback, bandit)
  tmdb.py    sync.py       TMDB client with retry/caching; background catalogue sync
  nlp.py                   conversational query understanding
  text.py                  word soup (v1 method) and semantic documents
  recsys/algorithms.py     EASE, PureSVD, ItemKNN, CB2CF, RRF, DPP, MMR, calibration, weighted rating
  recsys/models.py         runtime CF model + live catalogue index (embeddings, TF-IDF)
  recsys/engine.py         hybrid pipeline, bandit fusion, explanations
  routes.py                API: /api/chat, /api/movie/<id>, /api/feedback, /api/lab
  templates/ static/       chat.html + chat.js (assistant), movie.html + movie.js (movie page), lab.html
models/                    compact trained artefacts (≈ 6 MB) + metadata
scripts/                   prepare_movielens.py, fetch_training_content.py, train_and_evaluate.py
docs/                      RESEARCH.md, EVALUATION.md, results.json
notebooks/                 original v1 notebooks (kept for the record; tokens removed)
tests/                     pytest unit tests
```

## Re-training the collaborative models (optional)

The shipped `models/cf_models.npz` is ready to use. To reproduce it:

1. Download **MovieLens-25M** from https://grouplens.org/datasets/movielens/25m/ and unzip it.
2. `python scripts/prepare_movielens.py /path/to/ml-25m data/ml25m_implicit.npz`
3. `python scripts/fetch_training_content.py data/ml25m_implicit.npz data/train_content.jsonl`
4. `python scripts/train_and_evaluate.py data/ml25m_implicit.npz data/train_content.jsonl`

`data/` is git-ignored. Raw datasets never go into the repo (GitHub blocks files > 100 MB).

## Tests

```bash
pytest -q
```

## Credits

Movie data and images: [TMDB](https://www.themoviedb.org). This product uses the TMDB API but is not
endorsed or certified by TMDB. Interaction data: MovieLens-25M, GroupLens Research (F. M. Harper & J. A.
Konstan, ACM TiiS 2015). Embeddings: BAAI/bge-small-en-v1.5.
