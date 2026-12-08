<div align="center">

<img src="smartcine/static/img/logo.svg" width="64" alt="SmartCine logo">

# SmartCine

**Ask for movies the way you'd ask a friend.**
A conversational, research-grade movie recommender for Indian and world cinema.

[**▶ Try the live app**](https://arinsrini.github.io/SmartCine) ·
[Research paper (IEEE)](https://ieeexplore.ieee.org/document/11501030) ·
[How it works](#how-it-works) ·
[Run it locally](#run-it-locally) ·
[Deploy your own](#deploy-your-own)

[![Tests](https://github.com/ArinSrini/SmartCine/actions/workflows/tests.yml/badge.svg)](https://github.com/ArinSrini/SmartCine/actions/workflows/tests.yml)
[![Paper](https://img.shields.io/badge/IEEE-ICSCSS%202025-00629B)](https://doi.org/10.1109/ICSCSS64956.2025.11501030)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)
![Flask](https://img.shields.io/badge/flask-3-000000)

<img src="docs/screenshots/answer.png" width="900" alt="SmartCine answering a question">

</div>

---

## Contents

- [What is SmartCine?](#what-is-smartcine)
- [What you can ask](#what-you-can-ask)
- [Using the app](#using-the-app)
- [Screenshots](#screenshots)
- [Research](#research)
- [How it works](#how-it-works)
- [Run it locally](#run-it-locally)
- [Keeping the catalogue fresh](#keeping-the-catalogue-fresh)
- [Deploy your own](#deploy-your-own)
- [API](#api)
- [Where data is stored](#where-data-is-stored)
- [Project structure](#project-structure)
- [Re-training the models](#re-training-the-models)
- [Credits](#credits)

---

## What is SmartCine?

SmartCine is a movie assistant you simply talk to. Describe a mood, a genre, the actors you
love, an era, or even a half-remembered plot, and it answers like a search engine would: a
short answer, a ranked list of picks with the reason behind each one, and follow-up
suggestions. Every pick opens a full movie page with the plot, cast, trailers, budget and
revenue, and **where to stream, rent or buy it in India**.

Under the hood it is the continuation of our IEEE paper on movie filtering techniques
([below](#research)). The comparative study grew into a working hybrid recommender. It combines
collaborative filtering trained on 12 million MovieLens interactions, a cold-start bridge for brand-new
films, semantic and keyword search over synopses, and online learning from your 👍 / 👎.

**Highlights**

- 💬 **Natural-language chat.** Understands genres, moods, languages and industries (Tamil, Telugu,
  Malayalam, Hindi, Kannada, Korean…), actors and directors (typos and single names are fine),
  eras, ratings, runtime, exclusions ("no horror") and follow-ups ("only Tamil ones", "show more").
- 🔎 **"Which movie was it?"** Finds a film from people plus a plot hint
  (*"malayalam movie kamal haasan jayaram mimicry artist"* → **Chanakyan, 1989**) or from the plot alone.
- 🎞️ **Rich movie pages.** Title art, trailers, cast, director, certificate, runtime with an end time,
  budget and revenue, studios, Indian streaming/rent/buy providers, "why recommended" and "more like this".
- 🧠 **Learns your taste instantly.** No ratings forms: 👍, 👎 and ➕ adjust its recommendations in real time.
- 🆕 **Always current.** Live data from TMDB plus an automatic **month-end refresh** of new and upcoming
  releases in 12 languages.
- 🧪 **Research Lab.** Offline evaluation, the model pipeline and your learned preferences, inside the app.
- 🌗 Light / dark mode, a minimalist UI, chat threads, My List, and keyboard shortcuts for Mac and Windows.

## What you can ask

| You type | SmartCine does |
|---|---|
| `Tamil thrillers with Vijay Sethupathi` | language + genre + actor filters, then hybrid ranking |
| `90's telugu nagarjuna tabu family drama` | intersects both actors' complete filmographies → *Ninne Pelladatha, Aavida Maa Aavide, Sisindri* |
| `something like Interstellar but under 2 hours` | collaborative neighbours of the seed film, filtered by runtime |
| `malayalam film about a photo studio owner who vows not to wear slippers` | plot search over synopses → *Maheshinte Prathikaaram* |
| `feel-good malayalam movies rated 7+` | mood → genres, rating floor, ranked for you |
| `hidden gem korean movies` | high rating, low popularity, settled vote counts |
| `upcoming telugu action` · `latest tamil movies` | release-date windows, live from TMDB |
| `christopher nolen films` | typo-tolerant name resolution → Christopher Nolan |
| `more` · `only Tamil ones` · `no horror` · `newer` | refines the previous answer in the same thread |

## Using the app

1. **Ask.** Type naturally on the home screen and press Enter (Return on a Mac).
2. **Refine.** Use the follow-up box at the bottom, or click a *Related* suggestion.
3. **Explore.** Click any pick to open its movie page.
4. **Teach it.** On a movie page, ➕ saves to My List, 👍 / 👎 tune your profile.

**Ranking modes** (the menu inside the ask box) decide how the final list is arranged:

| Mode | What it does |
|---|---|
| **Diverse (DPP)**, the default | Picks a set that is relevant *and* varied, so you never get five near-identical films (Determinantal Point Process). |
| **Balanced (MMR)** | Builds the list one film at a time, each the best match that isn't too similar to those already picked (Maximal Marginal Relevance). |
| **Calibrated** | Keeps the list's genre mix close to your taste history (Steck, RecSys 2018). |
| **Most relevant** | Pure best-match order. |

The **Discovery ↔ Relevance slider** controls how strongly that variety is applied: towards
*Discovery* for surprising, lesser-known picks, towards *Relevance* for the safest matches.

The **ⓘ** button (top right) explains all of this inside the app; the **☀/☾** button switches light and dark mode.

| Shortcut | Mac | Windows / Linux |
|---|---|---|
| New thread | `⌘K` | `Ctrl K` |
| Send / new line | `Return` / `Shift+Return` | `Enter` / `Shift+Enter` |
| Close popups and trailers | `Esc` | `Esc` |

## Screenshots

> Posters and photos are replaced by grey placeholders in these screenshots; the live app shows the real artwork from TMDB.

| Home | Answer (dark mode) |
|---|---|
| <img src="docs/screenshots/home.png" alt="Home"> | <img src="docs/screenshots/answer-dark.png" alt="Answer in dark mode"> |
| **Movie page - Info and where to watch** | **SmartCine Recommendation, Cast and trailers** |
| <img src="docs/screenshots/movie.png" alt="Movie page"> | <img src="docs/screenshots/movie-details.png" alt="Movie details"> |
| **About / help** | **Research Lab** |
| <img src="docs/screenshots/about.png" alt="About popup"> | <img src="docs/screenshots/lab.png" alt="Research Lab"> |

---

## Research

### The paper

> **Enhancing Movie Recommendations: A Comparative Study of Filtering Techniques**
> Srinivasan Arindham, Narayanan Anirudh, Christopher Colombus C.
> School of Computer Science and Engineering, Vellore Institute of Technology, Chennai.
> *2025 3rd International Conference on Sustainable Computing and Smart Systems (ICSCSS)*, IEEE, pp. 1118–1124.
> DOI: [10.1109/ICSCSS64956.2025.11501030](https://doi.org/10.1109/ICSCSS64956.2025.11501030) ·
> IEEE Xplore: <https://ieeexplore.ieee.org/document/11501030>

**Summary.** The study compares the main families of movie recommenders: collaborative filtering
with matrix factorisation (SVD), content-based filtering, popularity-based ranking and a random
baseline. They sit inside one hybrid framework built on TMDb/IMDb metadata. Movies are represented as
"word soups" of genres, cast, crew and keywords, vectorised with CountVectorizer and compared with
cosine similarity. A modular pipeline covers API-based data collection, preprocessing and feature
engineering, model training with grid search and cross-validation, and a Flask web app. The
techniques are compared across thirteen metrics spanning accuracy (RMSE, precision, recall, F1),
coverage, novelty, personalisation, diversity, serendipity and cold-start robustness. The
SVD-centred hybrid comes out best on most of them. The paper also names the open problems: reliance
on explicit ratings, cold start for new users and items, explainability, and real-time feedback.

The paper is published by IEEE and is available on [IEEE Xplore](https://ieeexplore.ieee.org/document/11501030);
its PDF is not redistributed in this repository.

### Citing

```bibtex
@inproceedings{arindham2025enhancing,
  title     = {Enhancing Movie Recommendations: A Comparative Study of Filtering Techniques},
  author    = {Arindham, Srinivasan and Anirudh, Narayanan and Colombus C, Christopher},
  booktitle = {2025 3rd International Conference on Sustainable Computing and Smart Systems (ICSCSS)},
  pages     = {1118--1124},
  year      = {2025},
  publisher = {IEEE},
  doi       = {10.1109/ICSCSS64956.2025.11501030}
}
```

### What SmartCine v2 adds

Each open problem from the paper maps to a technique in this codebase
(details: [`docs/RESEARCH.md`](docs/RESEARCH.md)):

| Open problem in the paper | SmartCine v2 |
|---|---|
| Relies on explicit ratings | **EASE<sup>R</sup>** (Steck, WWW 2019) and **PureSVD** on *implicit* feedback (MovieLens-25M, 12.3M positives) |
| Cold start for new movies | **CB2CF** bridge (Barkan et al., RecSys 2019): content → collaborative factors, confidence-aware by language |
| Cold start for new users | Conversational seeds ("like Vikram") folded into the models instantly, with no retraining |
| Fixed hybrid weights | **Reciprocal Rank Fusion** with **per-user Thompson-sampling** weights learned from 👍 / 👎 |
| Diversity vs. accuracy | **DPP** (Chen et al., NeurIPS 2018), **MMR**, **calibration** (Steck, RecSys 2018) |
| Shallow text matching | **Hybrid retrieval**: TF-IDF over synopses + **bge-small** sentence embeddings |
| Explainability | Exact additive EASE attribution ("fans of X also loved this"), shared people, Jaccard overlap, per-signal shares |
| Static datasets | Live TMDB API + local cache, monthly auto-refresh, full regional catalogues on demand |

### Evaluation

Strong-generalisation protocol: 5,000 test users never seen in training; for each one, their earliest 80%
of interactions are the input and the latest 20% are the targets. Hyper-parameters are tuned on 2,000
separate validation users. The full table is in [`docs/EVALUATION.md`](docs/EVALUATION.md) and the
`/lab` page; reproduce it with `scripts/train_and_evaluate.py`.

| Model (warm start, 10k movies) | Recall@10 | NDCG@10 | Coverage@10 | Novelty |
|---|---:|---:|---:|---:|
| Random | 0.002 | 0.002 | 0.994 | 15.4 |
| Popularity | 0.066 | 0.061 | 0.008 | 8.0 |
| SmartCine v1 (CountVectorizer + cosine) | 0.005 | 0.005 | 0.121 | 16.3 |
| ItemKNN | 0.109 | 0.100 | 0.061 | 8.7 |
| PureSVD | 0.120 | 0.111 | 0.075 | 9.5 |
| **EASE<sup>R</sup>** | **0.139** | **0.125** | **0.147** | 9.4 |
| SmartCine v2 hybrid + DPP (θ = 0.7) | 0.136 | 0.122 | 0.133 | 9.3 |

| Cold start: movies the models never saw | Recall@10 |
|---|---:|
| SmartCine v1 (CountVectorizer + cosine) | 0.019 |
| Content-only semantic (bge-small) | 0.035 |
| Popularity | 0.095 |
| **CB2CF bridge** | **0.192** |

Notes:
- On warm users, EASE<sup>R</sup> alone was the most accurate, and fusing weaker signals did not add
  accuracy (an honest negative result). The hybrid's value shows in cold start, in conversational
  constraints and in diversity.
- MovieLens is mostly Western audiences up to 2019. Indian-language and recent titles are handled by
  live retrieval and the confidence-aware cold-start bridge.

---

## How it works

```mermaid
flowchart LR
    Q["Your message"] --> NLU["Understand<br/>genres · languages · people<br/>eras · ratings · plot words"]
    NLU --> R1["People: complete filmographies"]
    NLU --> R2["TMDB discover / trending / recs"]
    NLU --> R3["Hybrid search over synopses<br/>TF-IDF + bge embeddings"]
    NLU --> R4["EASE / PureSVD neighbours<br/>CB2CF for new films"]
    R1 & R2 & R3 & R4 --> S["Score with 9 signals"]
    S --> F["Reciprocal Rank Fusion<br/>Thompson-sampled weights"]
    F --> D["DPP / MMR / calibrated re-rank"]
    D --> A["Answer + picks + reasons"]
    A -. "👍 👎 ➕" .-> F
```

| Signal | What it captures |
|---|---|
| `ease` | Collaborative filtering, EASE<sup>R</sup> on MovieLens-25M |
| `svd` | PureSVD factors; CB2CF-predicted factors for films with no interaction data |
| `semantic` | Similarity to your taste profile (bge-small embeddings, Rocchio feedback) |
| `query` | Meaning of your words, matched against movie descriptions |
| `plot` | Exact word match against synopses (TF-IDF) |
| `lexical` | Cast / crew / keyword / genre overlap (the v1 "word soup", TF-IDF weighted) |
| `tmdb` | TMDB's crowd signals and the order of filtered results |
| `quality` | Bayesian-weighted rating × freshness |
| `explore` | Serendipity among long-tail titles |

---

## Run it locally

**Requirements:** Python 3.10+ and a free TMDB account.

1. **Get a TMDB token.** Sign up at [themoviedb.org](https://www.themoviedb.org/signup), then open
   [Settings → API](https://www.themoviedb.org/settings/api) and copy the **API Read Access Token**.
2. **Install and configure:**

   ```bash
   git clone https://github.com/ArinSrini/SmartCine.git
   cd SmartCine
   python3 -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   cp .env.example .env               # Windows: copy .env.example .env
   # open .env and paste your token after TMDB_READ_TOKEN=
   ```

3. **Run:**

   ```bash
   python app.py                      # → http://127.0.0.1:5000
   ```

The first start downloads a 65 MB embedding model once (into `~/.cache/smartcine`) and fills a local
cache in the background, so the first few questions are slower.

**VS Code:** open the folder, run the task *SmartCine: setup* (Cmd/Ctrl+Shift+P → *Tasks: Run Task*),
select the `.venv` interpreter, then press **F5** (*SmartCine: run app*). Tests: *SmartCine: run tests*.

### Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `TMDB_READ_TOKEN` | – | TMDB API Read Access Token (**required**; or `TMDB_API_KEY` for a v3 key) |
| `TMDB_REGION` | `IN` | Country for streaming providers, certificates and release dates |
| `SMARTCINE_DATA_DIR` | `./instance` | Where the local SQLite database lives |
| `SMARTCINE_AUTO_REFRESH` | `1` | Set to `0` to switch off the month-end refresh |
| `REFRESH_TOKEN` | – | Shared secret for `POST /api/admin/refresh` (needed for hosted deployments) |
| `SMARTCINE_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-embedding model |

## Keeping the catalogue fresh

SmartCine never ships a frozen dataset; movies come live from TMDB and are cached locally.

| When | What happens |
|---|---|
| Every start | Background sync of this week's trending, now-playing, upcoming and regional lists |
| **Month end** (last day, from 18:00), plus a catch-up if the app was off | **Automatic refresh**: new and upcoming releases from the last 45 days to the next 90, in 12 languages, added to the catalogue and indexed |
| Hosted app | The [`monthly-refresh`](.github/workflows/monthly-refresh.yml) GitHub Action wakes the Cloud Run service at month end and runs the same refresh |
| On demand | `flask --app app refresh` |
| Once, recommended | `flask --app app sync --deep`: every Tamil, Telugu, Malayalam, Hindi, Kannada, Bengali and Marathi film since 1950 plus ~13k well-known English films (≈ 48k movies), indexed for plot search. Takes about 10–20 min |

The date of the last refresh and the number of new movies are shown on the Research Lab page.

## Deploy your own

GitHub Pages only serves static files, so the Python app runs on **Google Cloud Run**, which scales to
zero when idle. The GitHub Pages site (`https://<user>.github.io/SmartCine`) is the public front door:
it wakes the app and shows it full-screen.

The live app at [arinsrini.github.io/SmartCine](https://arinsrini.github.io/SmartCine) runs this way, on
Cloud Run in Mumbai (`asia-south1`): [smartcine-894697107995.asia-south1.run.app](https://smartcine-894697107995.asia-south1.run.app).

**One-time setup (about 15 minutes)**

1. **Google Cloud account:** sign in at [console.cloud.google.com](https://console.cloud.google.com) and
   start the free trial (new accounts get $300 of credit; the card is only charged if you later click
   *Upgrade*). Create a project, e.g. `smartcine`.
2. **Safety limits** (Billing → Budgets & alerts):
   - a **budget alert** of ₹50 on the project, so any spend at all is emailed to you;
   - a **spend cap** (*Spend cap enforcement*) of ₹100 on the project's **Cloud Run** service, which pauses
     the app if it is ever reached and resets next month.
3. **Deploy from Cloud Shell:** click `>_` (Activate Cloud Shell) in the console and run:

   ```bash
   git clone https://github.com/ArinSrini/SmartCine.git && cd SmartCine
   gcloud config set project <your-project-id>
   bash deploy/cloudrun.sh
   ```

   The script asks for your TMDB token and a refresh secret (hidden input, never saved in the repo),
   builds the `Dockerfile` with Cloud Build and deploys a public service. It prints the app's URL
   (`https://smartcine-…run.app`).
4. **GitHub → Settings → Secrets and variables → Actions:** variable `APP_URL` = that URL; secret
   `REFRESH_TOKEN` = the same refresh secret. Then run **Publish site to GitHub Pages** in the Actions tab.

Re-run `bash deploy/cloudrun.sh` (after `git pull`) to deploy new changes.

**Cost guard rails built into the deploy script**

| Setting | Why |
|---|---|
| min instances **0** | nothing runs, and nothing is billed, while nobody is using the app |
| max instances **1** | traffic spikes or bots cannot multiply the bill |
| request-based billing | CPU is billed only while a request is being answered |
| 1 vCPU · 2 GiB | the free 180,000 vCPU-s and 360,000 GiB-s both last about 50 *active* hours a month |
| image pruning | after each deploy, older images are deleted (never the one the live app uses), so storage stays at one ~265 MB image, inside the free 0.5 GB |
| source cleanup | uploaded source archives are deleted after each build |
| month-end refresh in-request | the refresh runs inside one request, so no always-on CPU is needed |

Things that are not covered by any free tier, so a busy month can cost a few cents once the trial is
over: outbound traffic to visitors outside North America (the app sends only text, since posters load
straight from TMDB) and the build/source archive for a few minutes during each deploy.

**Notes**
- After ~15 minutes without visitors the app sleeps; the next visit takes a few extra seconds to start,
  and the first answers rebuild its working catalogue from TMDB.
- Cloud Run's disk is temporary. Visitors' likes, My List and learned preferences are mirrored in their
  browser and restored automatically after a restart.
- GitHub pauses scheduled workflows in repositories with no activity for 60 days. Re-enable
  *Monthly movie refresh* in the Actions tab if that happens.

**Zero-cost alternative (no card at all): Render.** `render.yaml` deploys a free Render web service
(Render → New → Blueprint → this repository). Without a payment method Render suspends a free service
at its limits instead of charging. The free instance is small (512 MB, 0.1 CPU), so this build uses a
lighter embedding model (Model2Vec `potion-base-8M` with its own cold-start bridge) and answers are
noticeably slower.

Any other container host works too: `docker build -t smartcine . && docker run -p 8080:8080 -e TMDB_READ_TOKEN=... smartcine`.

## API

| Method & path | Purpose |
|---|---|
| `POST /api/chat` | `{message, state, diversity, rerank}` → `{answer, items, understood, related, state}` |
| `GET /api/movie/<tmdb_id>` | Full movie details (cast, videos, providers, budget…) |
| `GET /api/movie/<tmdb_id>/more` | "More like this" |
| `POST /api/feedback` | `{movie_id, action}`: `like`, `dislike`, `list`, or `unlike` / `undislike` / `unlist` |
| `GET /api/profile` · `POST /api/reset` | Your likes, list and learned weights / reset them |
| `GET /api/profile/export` · `POST /api/profile/restore` | Portable copy of the profile, kept in the browser and restored after a server restart |
| `GET /api/lab` | Evaluation results, model metadata, last refresh |
| `GET /api/health` | Liveness and catalogue size |
| `POST /api/admin/refresh` | Trigger the monthly refresh (header `X-Refresh-Token`) |

Users are anonymous: the browser keeps a random ID and sends it as `X-User` (a cookie is the fallback).

## Where data is stored

| Where | What |
|---|---|
| `instance/smartcine.db` (SQLite, git-ignored) | TMDB response cache, movie catalogue, synopsis embeddings, likes / My List, learned weights, last refresh |
| Browser `localStorage` | Chat threads (Recent), theme, anonymous user ID, and a copy of your likes / My List / learned weights (restored if the server's disk was wiped) |
| `~/.cache/smartcine/` | The embedding model |
| `models/` (in git, ≈ 8 MB) | Trained collaborative models and their metadata |

Delete `instance/` to reset the local backend; it is rebuilt automatically.

## Project structure

```
app.py                       Flask entry point (+ `flask --app app sync | refresh`)
smartcine/
  config.py db.py            settings (.env) and the SQLite backend
  tmdb.py sync.py            TMDB client with retry + cache; catalogue sync (incl. --deep)
  scheduler.py               month-end automatic refresh
  nlp.py                     conversational query understanding
  text.py                    word soup (v1) and semantic documents
  recsys/algorithms.py       EASE, PureSVD, ItemKNN, CB2CF, RRF, DPP, MMR, calibration
  recsys/models.py           runtime CF model + catalogue index (embeddings, TF-IDF)
  recsys/engine.py           hybrid pipeline, filmographies, bandit fusion, explanations
  routes.py                  HTTP API and pages
  templates/ static/         chat, movie page, research lab (vanilla JS, no build step)
models/                      trained artefacts (cf_models.npz, cf_meta.json)
scripts/                     prepare_movielens.py, fetch_training_content.py, train_and_evaluate.py
docs/                        RESEARCH.md, EVALUATION.md, results.json, screenshots/
site/                        GitHub Pages front door
deploy/cloudrun.sh           one-command Google Cloud Run deployment
.github/workflows/           tests, GitHub Pages, monthly refresh
notebooks/                   original 2024 notebooks
tests/                       pytest suite
```

## Re-training the models

The shipped models in `models/` are ready to use. To reproduce them and the evaluation:

```bash
# 1. MovieLens-25M from https://grouplens.org/datasets/movielens/25m/
python scripts/prepare_movielens.py /path/to/ml-25m data/ml25m_implicit.npz
# 2. Movie content for those films from TMDB
python scripts/fetch_training_content.py data/ml25m_implicit.npz data/train_content.jsonl
# 3. Train EASE / PureSVD / CB2CF, evaluate everything, write models/ and docs/
python scripts/train_and_evaluate.py data/ml25m_implicit.npz data/train_content.jsonl
```

Run the tests with `pytest -q`.

## Credits

- **Authors:** Arindham Srinivasan and Anirudh Narayanan, with Christopher Colombus C
  (School of Computer Science and Engineering, VIT Chennai).
- **Movie data and images:** [TMDB](https://www.themoviedb.org). *This product uses the TMDB API but is not
  endorsed or certified by TMDB.* Streaming availability is provided to TMDB by JustWatch.
- **Interaction data:** [MovieLens-25M](https://grouplens.org/datasets/movielens/25m/), F. M. Harper and
  J. A. Konstan, *ACM TiiS* 2015.
- **Embeddings:** [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) via fastembed.
- Algorithms by Steck (EASE<sup>R</sup>, calibration), Cremonesi et al. (PureSVD), Barkan et al. (CB2CF),
  Chen et al. (fast DPP), Carbonell & Goldstein (MMR) and Cormack et al. (RRF). Full references are in
  [`docs/RESEARCH.md`](docs/RESEARCH.md).
