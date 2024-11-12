# SmartCine v2: Research Notes

This document explains how SmartCine v2 extends the hybrid framework in

> S. Arindham, N. Anirudh, C. Christopher Colombus, *"Enhancing Movie Recommendations: A
> Comparative Study of Filtering Techniques"*, Proc. 3rd ICSCSS 2025, IEEE,
> doi:10.1109/ICSCSS64956.2025.11501030

The ICSCSS paper used CountVectorizer + cosine similarity for content, rating-based SVD for
collaborative filtering, and popularity and random baselines. It reported results on 13 metrics and
named open problems: (i) **dependence on explicit ratings**, (ii) **cold start for new users and items**,
(iii) **explainability and fairness**, (iv) **real-time feedback**, (v) **diversity, novelty and
serendipity**, and (vi) "hybrid ensembling which dynamically weights each method's output based on
past performance". v2 adds one technique for each of these, chosen to run on a laptop (no GPU) and
to stay interpretable, which keeps the paper's argument against black-box deep models.

| Gap in the ICSCSS paper | v2 technique | Where |
|---|---|---|
| Explicit ratings needed; rating-SVD optimises RMSE, not ranking | **EASE<sup>R</sup>** closed-form implicit autoencoder (Steck, WWW 2019) + **PureSVD** top-N factorisation (Cremonesi et al., RecSys 2010) on implicit feedback | `recsys/algorithms.py` |
| Cold start for new items (this week's releases) | **CB2CF** content→collaborative bridge (Barkan et al., RecSys 2019): ridge map from bge-small embeddings + metadata into PureSVD factor space | `CB2CF`, `features.py` |
| Cold start for new users | Conversational seeds ("like Vikram") folded into EASE/PureSVD *without retraining* (user vector = history × B, or history × Q) | `engine.user_history` |
| Shallow text matching (CountVectorizer on name tokens) | **Dense semantic retrieval** with `BAAI/bge-small-en-v1.5` (MTEB-strong, 33M params, ONNX) + the original word-soup kept as a TF-IDF lexical channel | `embed.py`, `text.py` |
| Fixed hybrid weights | **Reciprocal Rank Fusion** (Cormack et al., SIGIR 2009) with **per-user Thompson-sampling** weights: each channel is a Beta-Bernoulli arm, rewarded by 👍/➕ in proportion to its RRF share | `engine.thompson_weights`, `engine.feedback` |
| Diversity / serendipity traded off by hand | **Fast greedy DPP MAP** re-ranking (Chen et al., NeurIPS 2018); also **MMR** (Carbonell & Goldstein 1998) and **calibration** (Steck, RecSys 2018); a user-facing relevance↔discovery slider | `dpp_greedy`, `mmr`, `calibrate` |
| Popularity bias / low-vote noise | **Bayesian weighted rating** prior + an explicit **exploration** channel for long-tail titles; Gini exposure reported | `weighted_rating`, `engine.channels` |
| Explainability (LIME/SHAP cited as future work) | **Exact additive attribution**: EASE score = Σ<sub>i∈history</sub> B<sub>i,j</sub>, so "because you liked X" names the history item that contributes the most; plus shared people, **Jaccard** overlap (paper Eq. 2) and per-channel contribution bars | `engine.explain`, `CFModel.ease_contributors` |
| Known-item questions ("which movie had…") | **Filmography intersection** for named people (billing-order weighted) and **hybrid sparse + dense retrieval** over synopses (TF-IDF ∪ bge, fused by RRF), with a relaxation ladder when constraints over-specify | `engine.filmography`, `CatalogIndex.plot_search` |
| Static datasets | Live **TMDB API** retrieval with a SQLite cache/catalogue: no bulk data in the repo | `tmdb.py`, `db.py`, `sync.py` |
| Form-based 4-question bot | **Conversational NLU**: genres, moods, languages and industries, eras, ratings, runtime, negation, multi-turn refinement, and typo-tolerant person/title resolution (TMDB search + RapidFuzz edit distance with a popularity prior) | `nlp.py` |

## Models in more detail

**EASE<sup>R</sup>.** Solves min<sub>B</sub> ‖X − XB‖² + λ‖B‖² s.t. diag(B)=0 in closed form:
P = (XᵀX + λI)⁻¹, B = I − P·diagMat(1 ⊘ diag(P)). It has one hyper-parameter (λ, tuned on
validation users). It often matches or beats deep models (Mult-VAE, NCF) on MovieLens. Serving uses
the top-150 weights per row (≈3 MB), so scoring a user is a sparse sum over their history.

**PureSVD + CB2CF.** PureSVD factorises the binary user–item matrix, X ≈ UΣVᵀ. Items get factors
q<sub>i</sub> = V<sub>i</sub>√Σ, and a user is folded in as p = Σ<sub>i∈history</sub> q<sub>i</sub>.
For a movie with no interactions, CB2CF predicts q̂ = f(content) with a ridge regressor trained on
warm movies, so p·q̂ gives a collaborative score on day one.

**Fusion and online learning.** Channel c ranks candidates. The fused score is
s(i) = Σ<sub>c</sub> w<sub>c</sub>/(60 + rank<sub>c</sub>(i)). w<sub>c</sub> = prior<sub>c</sub>·(0.5 + θ<sub>c</sub>)
with θ<sub>c</sub> ~ Beta(α<sub>c</sub>, β<sub>c</sub>), drawn per request. Feedback on item i with
reward r updates α<sub>c</sub> += r·share<sub>c</sub>(i) and β<sub>c</sub> += (1−r)·share<sub>c</sub>(i).
This is the "dynamically weights each method's output based on past performance" mechanism from the
paper, made concrete.

**DPP diversity.** The kernel is L = diag(q)·S·diag(q), with S the cosine similarity of item
embeddings and q = exp(α·relevance), α = θ/(2(1−θ)). Greedy MAP picks the subset that maximises
det(L<sub>Y</sub>), which balances relevance against redundancy. Cost is O(k²n).

## Evaluation protocol

`scripts/train_and_evaluate.py` reproduces every number in [`EVALUATION.md`](EVALUATION.md):

* **Data**: MovieLens-25M (ratings ≥ 4 are positives), the 10k most-interacted movies aligned to
  TMDB ids, with content fetched from the TMDB API.
* **Strong generalisation**: 5,000 test and 2,000 validation users are excluded from training. Each
  held-out user's earliest 80% of positives are the input, and the latest 20% are targets
  (temporal, no leakage). Hyper-parameters (EASE λ, PureSVD k, fusion weights) are tuned only on
  validation users.
* **Metrics**: Recall, Precision, F1, NDCG, Hit-rate @10/20, MRR@20, catalogue coverage, novelty
  (self-information), intra-list similarity (ILS, lower is more diverse), personalisation, and Gini
  exposure. This set is a superset of the ICSCSS paper's 13 metrics, minus RMSE. RMSE is not a
  meaningful measure for top-N ranking from implicit feedback.
* **Cold-start experiment**: 10% of movies are removed from the CF training matrix. Test users'
  future interactions with those movies must be ranked among them.

## Key findings (from [`EVALUATION.md`](EVALUATION.md))

1. **Implicit-feedback models beat the v1 content method by an order of magnitude.** EASE<sup>R</sup>
   reaches Recall@10 = 0.139 / NDCG@10 = 0.125, versus 0.005 / 0.004 for the v1
   CountVectorizer + cosine recommender. It also beats PureSVD (0.120), ItemKNN
   (0.109) and Popularity (0.066). The shipped top-150 sparsification keeps
   98% of the accuracy at about 3 MB.
2. **For warm users, fusion does not add accuracy.** On validation users with rich histories, every
   fusion grid point that mixed weaker channels into EASE lowered NDCG slightly, so the tuned warm weights
   are EASE-only. This is an honest negative result. The extra channels earn their place elsewhere: in
   the cold-start setting, and for conversational constraints (language, people, eras) that a
   collaborative model cannot express.
3. **The CB2CF bridge solves item cold start.** On movies the CF model never saw, it reaches
   Recall@10 = 0.192. That is 5.4× pure semantic content
   (0.035), 10× the v1 method (0.019) and
   2.0× popularity (0.095). In the app this is what lets a release from this
   week, or any post-2019 film, get collaborative recommendations.
4. **Diversity is a controllable trade-off.** DPP with θ = 0.5 lowers intra-list similarity from
   0.593 to 0.577 for a 3% recall cost. θ = 0.7 is nearly free. The chat
   exposes this as the Discovery ↔ Relevance slider.
5. **Caveats.** Offline metrics use MovieLens users, who are mostly Western audiences up to 2019. The
   app's Indian-language and post-2019 coverage comes from live TMDB retrieval and the cold-start bridge.
   It should be validated with a user study (see "Ideas for a follow-up paper"). Each cold-start
   experiment uses one random 10% item split; averaging over several seeds would tighten the estimate.

## Ideas for a follow-up paper

1. Replace the ridge CB2CF with a small two-tower MLP and compare. The ridge is the interpretable
   baseline.
2. Off-policy evaluation of the bandit fusion with logged impressions (the `impressions` table
   already logs channel credits), e.g. IPS/SNIPS estimators.
3. A user study comparing perceived diversity across DPP, MMR and calibration (the slider and
   re-ranker switch are in the UI).
4. LLM-based query understanding as an optional channel. The rule-and-retrieval parser is the
   no-cost baseline.
5. Regional fairness: exposure parity across Indian language industries (Gini by language).

## References

1. H. Steck. Embarrassingly Shallow Autoencoders for Sparse Data. *WWW 2019*.
2. P. Cremonesi, Y. Koren, R. Turrin. Performance of Recommender Algorithms on Top-N Recommendation Tasks. *RecSys 2010*.
3. O. Barkan, N. Koenigstein, E. Yogev, O. Katz. CB2CF: A Neural Multiview Content-to-Collaborative Filtering Model for Completely Cold Item Recommendations. *RecSys 2019*.
4. L. Chen, G. Zhang, H. Zhou. Fast Greedy MAP Inference for Determinantal Point Process to Improve Recommendation Diversity. *NeurIPS 2018*.
5. H. Steck. Calibrated Recommendations. *RecSys 2018*.
6. G. Cormack, C. Clarke, S. Buettcher. Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods. *SIGIR 2009*.
7. J. Carbonell, J. Goldstein. The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries. *SIGIR 1998*.
8. O. Chapelle, L. Li. An Empirical Evaluation of Thompson Sampling. *NeurIPS 2011*.
9. S. Xiao, Z. Liu, P. Zhang, N. Muennighoff. C-Pack: Packaged Resources To Advance General Chinese Embedding (BGE). 2023.
10. F. M. Harper, J. A. Konstan. The MovieLens Datasets: History and Context. *ACM TiiS 2015*.
11. H. Steck et al. Deep Learning for Recommender Systems: A Netflix Case Study. *AI Magazine 2021* (cited as [9] in the ICSCSS paper).
12. D. Liang, R. G. Krishnan, M. D. Hoffman, T. Jebara. Variational Autoencoders for Collaborative Filtering. *WWW 2018* (strong-generalisation protocol).
