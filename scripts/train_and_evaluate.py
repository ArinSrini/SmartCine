"""Offline training + evaluation for SmartCine v2.

Data  : MovieLens-25M (ratings >= 4 treated as implicit positives), top-10k movies,
        aligned to TMDB ids; movie content pulled from the TMDB API.
Split : strong generalisation - held-out users never seen in training. For each test
        user the earliest 80% of interactions are the fold-in history and the latest 20%
        are the targets (temporal, leakage-free).
Output: models/*.npz (compact artefacts for the web app) and docs/results.json / .md.

usage:
  python scripts/train_and_evaluate.py data/ml25m_implicit.npz data/train_content.jsonl
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smartcine.config import Config  # noqa: E402
from smartcine.recsys import algorithms as A  # noqa: E402
from smartcine.recsys.embed import Embedder  # noqa: E402
from smartcine.recsys.features import content_features  # noqa: E402
from smartcine.text import lexical_soup, semantic_doc  # noqa: E402

RNG = np.random.default_rng(42)
EVAL_ONLY = "--eval-only" in sys.argv
K_EVAL = (10, 20)
N_TEST, N_VAL = 5000, 2000
DATA = ROOT / "data"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- data
def load(npz, content_path):
    d = np.load(npz, allow_pickle=True)
    u, i, t = d["u"].astype(np.int64), d["i"].astype(np.int64), d["t"]
    tmdb = d["tmdbId"].astype(np.int64)
    content = {}
    for line in open(content_path):
        r = json.loads(line)
        if "error" not in r or r.get("title"):
            content[r["id"]] = r
    keep_items = np.array([tid in content for tid in tmdb])
    remap = -np.ones(len(tmdb), np.int64)
    remap[keep_items] = np.arange(keep_items.sum())
    m = keep_items[i]
    u, i, t = u[m], remap[i[m]], t[m]
    tmdb = tmdb[keep_items]
    recs = [content[x] for x in tmdb]
    _, u = np.unique(u, return_inverse=True)
    log(f"interactions={len(u):,} users={u.max() + 1:,} items={len(tmdb):,}")
    return u, i, t, tmdb, recs


def split(u, i, t, n_users):
    order = np.lexsort((t, u))
    u, i, t = u[order], i[order], t[order]
    starts = np.searchsorted(u, np.arange(n_users + 1))
    counts = np.diff(starts)
    eligible = np.where(counts >= 10)[0]
    held = RNG.choice(eligible, N_TEST + N_VAL, replace=False)
    test_u, val_u = held[:N_TEST], held[N_TEST:]
    is_held = np.zeros(n_users, bool)
    is_held[held] = True

    def folds(users):
        hist, targ = {}, {}
        for x in users:
            items = i[starts[x]:starts[x + 1]]
            c = int(np.ceil(len(items) * 0.8))
            hist[x], targ[x] = items[:c], set(items[c:].tolist())
        return hist, targ

    tr = ~is_held[u]
    return (u[tr], i[tr]), folds(test_u), folds(val_u)


# ----------------------------------------------------------------------------- metrics
def evaluate(name, recommend, hist, targ, pop_count, emb, n_items, k_list=K_EVAL):
    users = list(hist)
    res = {f"{m}@{k}": [] for k in k_list for m in ("recall", "ndcg", "precision", "hit")}
    res["mrr@20"] = []
    lists = []
    K = max(k_list)
    for x in users:
        rec = recommend(hist[x], K)
        lists.append(rec[:10])
        T = targ[x]
        rel = np.array([1.0 if r in T else 0.0 for r in rec[:K]])
        for k in k_list:
            h = rel[:k].sum()
            res[f"recall@{k}"].append(h / min(k, len(T)))
            res[f"precision@{k}"].append(h / k)
            res[f"hit@{k}"].append(float(h > 0))
            dcg = (rel[:k] / np.log2(np.arange(2, k + 2))).sum()
            idcg = (1 / np.log2(np.arange(2, min(k, len(T)) + 2))).sum()
            res[f"ndcg@{k}"].append(dcg / idcg)
        nz = np.nonzero(rel)[0]
        res["mrr@20"].append(1 / (nz[0] + 1) if len(nz) else 0.0)
    out = {m: float(np.mean(v)) for m, v in res.items()}
    out["f1@10"] = 2 * out["precision@10"] * out["recall@10"] / (out["precision@10"] + out["recall@10"] + 1e-12)
    flat = np.concatenate(lists)
    out["coverage@10"] = len(np.unique(flat)) / n_items
    p = pop_count / pop_count.sum()
    out["novelty@10"] = float(np.mean(-np.log2(p[flat] + 1e-12)))
    ils = []
    for L in lists[:2000]:
        E = emb[L]
        S = E @ E.T
        ils.append((S.sum() - np.trace(S)) / (len(L) * (len(L) - 1)))
    out["ils@10"] = float(np.mean(ils))
    sets = [set(map(int, L)) for L in lists]
    pairs = RNG.integers(0, len(sets), size=(3000, 2))
    out["personalization@10"] = float(1 - np.mean([len(sets[a] & sets[b]) / 10 for a, b in pairs if a != b]))
    # Gini index of exposure (lower = fairer exposure across the catalogue)
    cnt = np.sort(np.bincount(flat, minlength=n_items)).astype(np.float64)
    n = len(cnt)
    out["gini@10"] = float((np.sum((2 * np.arange(1, n + 1) - n - 1) * cnt)) / (n * cnt.sum()))
    log(f"{name:<34} R@10={out['recall@10']:.4f} N@10={out['ndcg@10']:.4f} "
        f"cov={out['coverage@10']:.3f} nov={out['novelty@10']:.2f} ils={out['ils@10']:.3f}")
    return out


def topk_excluding(scores, seen, k):
    s = scores.copy()
    s[seen] = -np.inf
    idx = np.argpartition(-s, k)[:k]
    return idx[np.argsort(-s[idx])]


# ----------------------------------------------------------------------------- main
def main(npz, content_path):
    MODELS.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    u, i, t, tmdb, recs = load(npz, content_path)
    n_users, n_items = int(u.max() + 1), len(tmdb)
    (tu, ti), (test_h, test_t), (val_h, val_t) = split(u, i, t, n_users)
    X = A.to_csr(tu, ti, n_users, n_items)
    X.data[:] = 1
    X.sum_duplicates()
    X.data[:] = 1
    pop = np.asarray(X.sum(0)).ravel()
    log(f"train nnz={X.nnz:,}")

    # ---- content representations
    emb_path = DATA / "train_emb.npy"
    if emb_path.exists():
        emb = np.load(emb_path)
    else:
        log("embedding item documents with", Config.EMBED_MODEL)
        enc = Embedder(Config.EMBED_MODEL, Config.EMBED_CACHE)
        emb = enc.encode([semantic_doc(r) for r in recs], batch_size=64)
        np.save(emb_path, emb)
    log("emb", emb.shape)
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    soups = [lexical_soup(r) for r in recs]
    cv = CountVectorizer(token_pattern=r"\S+")
    lex = cv.fit_transform(soups).astype(np.float32)
    lex = sp.csr_matrix(lex.multiply(1 / (np.sqrt(lex.multiply(lex).sum(1)) + 1e-9)))
    tfv = TfidfVectorizer(token_pattern=r"\S+", sublinear_tf=True)
    lex_tfidf = tfv.fit_transform(soups)

    def hist_profile(h, M):
        return np.asarray(M[h].mean(0)).ravel()

    # ---- baselines
    results = {}

    def run(name, fn, hist=test_h, targ=test_t):
        results[name] = evaluate(name, fn, hist, targ, pop, emb, n_items)

    run("Random", lambda h, k: RNG.choice(np.setdiff1d(np.arange(n_items), h), k, replace=False))
    pop_rank = np.argsort(-pop)
    run("Popularity", lambda h, k: [x for x in pop_rank[:k + len(h)] if x not in set(h)][:k])

    # Paper v1 method: CountVectorizer word-soup + cosine similarity
    def v1(h, k):
        prof = np.asarray(lex[h].sum(0)).ravel()
        return topk_excluding(lex @ prof, h, k)
    run("SmartCine v1 (CountVec+cosine)", v1)

    def tfidf_cb(h, k):
        prof = np.asarray(lex_tfidf[h].mean(0)).ravel()
        return topk_excluding(lex_tfidf @ prof, h, k)
    run("Content TF-IDF", tfidf_cb)

    def semantic(h, k):
        prof = emb[h].mean(0)
        return topk_excluding(emb @ prof, h, k)
    run("Content semantic (bge-small)", semantic)

    # ItemKNN
    log("fitting ItemKNN")
    kidx, kval = A.itemknn_fit(X, k=200)
    run("ItemKNN (cosine)", lambda h, k: topk_excluding(A.ease_scores_sparse(h, np.ones(len(h)), kidx, kval, n_items), h, k))

    # PureSVD - tune k on validation
    best = None
    for kf in (64, 128, 256):
        Q, _ = A.puresvd_fit(X, k=kf)
        r = evaluate(f"  val PureSVD k={kf}", lambda h, k: topk_excluding(Q @ Q[h].sum(0), h, k), val_h, val_t, pop, emb, n_items)
        if best is None or r["ndcg@10"] > best[0]:
            best = (r["ndcg@10"], kf, Q)
    _, k_svd, Qbest = best
    run(f"PureSVD (k={k_svd})", lambda h, k: topk_excluding(Qbest @ Qbest[h].sum(0), h, k))
    # 128-d factors are what we ship / bridge into (good trade-off in size)
    Q128, s128 = A.puresvd_fit(X, k=128)

    # EASE - tune lambda on validation
    log("fitting EASE")
    G = (X.T @ X).toarray().astype(np.float64)
    best = None
    for lam in (200.0, 500.0, 1000.0, 2000.0):
        Gl = G.copy()
        Gl[np.diag_indices(n_items)] += lam
        P = np.linalg.inv(Gl)
        B = (P / (-np.diag(P))).astype(np.float32)
        np.fill_diagonal(B, 0)
        r = evaluate(f"  val EASE lam={lam:g}", lambda h, k: topk_excluding(B[h].sum(0), h, k), val_h, val_t, pop, emb, n_items)
        if best is None or r["ndcg@10"] > best[0]:
            best = (r["ndcg@10"], lam, B)
        del P, Gl
    _, lam, B = best
    del G, best
    run(f"EASE^R (lambda={lam:g})", lambda h, k: topk_excluding(B[h].sum(0), h, k))
    eidx, evals = A.topk_sparsify(B, k=150)
    del B
    run("EASE^R top-150 sparsified (shipped)", lambda h, k: topk_excluding(
        A.ease_scores_sparse(h, np.ones(len(h)), eidx, evals, n_items), h, k))

    # CB2CF bridge: content -> PureSVD factor space (trained on warm items)
    F = content_features(emb, recs)
    bridge = A.CB2CF(alpha=5.0).fit(F, Q128 * np.sqrt(s128)[None, :] / np.sqrt(s128).mean())

    # ---- Hybrid: weighted RRF of EASE + PureSVD + semantic + lexical (weights tuned on val)
    def channels(h, depth=200):
        return {
            "ease": list(topk_excluding(A.ease_scores_sparse(h, np.ones(len(h)), eidx, evals, n_items), h, depth)),
            "svd": list(topk_excluding(Q128 @ Q128[h].sum(0), h, depth)),
            "semantic": list(topk_excluding(emb @ emb[h].mean(0), h, depth)),
            "lexical": list(topk_excluding(lex_tfidf @ np.asarray(lex_tfidf[h].mean(0)).ravel(), h, depth)),
        }

    grid = [dict(ease=1, svd=0, semantic=0, lexical=0), dict(ease=1, svd=.1, semantic=0, lexical=0),
            dict(ease=1, svd=.05, semantic=.05, lexical=0), dict(ease=1, svd=.1, semantic=.05, lexical=.05),
            dict(ease=1, svd=.2, semantic=.05, lexical=.05), dict(ease=1, svd=.05, semantic=.02, lexical=.08),
            dict(ease=1, svd=.3, semantic=.15, lexical=.1), dict(ease=1, svd=.5, semantic=.25, lexical=.1)]
    vh = dict(list(val_h.items())[:1000])
    vcache = {x: channels(h) for x, h in vh.items()}
    best = None
    for w in grid:
        r = evaluate(f"  val RRF {w}", lambda h, k, _w=w: _rrf_top(vcache[_key(vh, h)], _w, k), vh, val_t, pop, emb, n_items)
        if best is None or r["ndcg@10"] > best[0]:
            best = (r["ndcg@10"], w)
    w_best = best[1]
    log("best fusion weights", w_best)

    tcache = {}

    def hybrid(h, k):
        key = h.tobytes()
        if key not in tcache:
            tcache[key] = channels(h)
        return _rrf_top(tcache[key], w_best, k)
    run("SmartCine v2 Hybrid (RRF, tuned weights)", hybrid)

    def hybrid_dpp(h, k, theta=0.8):
        key = h.tobytes()
        sc, _ = A.rrf(tcache[key], w_best)
        cand = sorted(sc, key=sc.get, reverse=True)[:60]
        sel = A.dpp_greedy(np.array([sc[c] for c in cand]), emb[cand], k, theta=theta)
        return [cand[j] for j in sel]
    for th in (0.9, 0.7, 0.5):
        run(f"SmartCine v2 Hybrid + DPP (θ={th})", lambda h, k, _t=th: hybrid_dpp(h, k, theta=_t))
    run("SmartCine v2 Hybrid + MMR (λ=0.7)", lambda h, k: _mmr(tcache[h.tobytes()], w_best, emb, k))

    # ---- Cold-start experiment: 10% of items completely unseen by CF models.
    log("cold-start experiment")
    cold = RNG.choice(n_items, n_items // 10, replace=False)
    is_cold = np.zeros(n_items, bool)
    is_cold[cold] = True
    warm = np.where(~is_cold)[0]
    Xw = X.copy().tolil()
    Xw[:, cold] = 0
    Xw = Xw.tocsr()
    Xw.eliminate_zeros()
    Qw, sw = A.puresvd_fit(Xw, k=128)
    Qw = Qw * np.sqrt(sw)[None, :] / np.sqrt(sw).mean()
    br = A.CB2CF(alpha=5.0).fit(F[warm], Qw[warm])
    Qhat = br.predict(F)
    ch, ct = {}, {}
    for x, h in test_h.items():
        T = {y for y in test_t[x] if is_cold[y]}
        hw = h[~is_cold[h]]
        if T and len(hw):
            ch[x], ct[x] = hw, T
    cold_ids = np.where(is_cold)[0]
    tmdb_votes = np.array([r.get("vote_count") or 0 for r in recs], np.float64)

    def only_cold(scores, k):
        s = scores[cold_ids]
        o = np.argsort(-s)[:k]
        return cold_ids[o]
    cold_res = {}

    def crun(name, fn):
        cold_res[name] = evaluate("  cold " + name, fn, ch, ct, pop, emb, n_items)
    crun("Random", lambda h, k: RNG.choice(cold_ids, k, replace=False))
    crun("Popularity (TMDB votes)", lambda h, k: only_cold(tmdb_votes, k))
    crun("SmartCine v1 (CountVec+cosine)", lambda h, k: only_cold(lex @ np.asarray(lex[h].sum(0)).ravel(), k))
    crun("Content semantic (bge-small)", lambda h, k: only_cold(emb @ emb[h].mean(0), k))
    crun("CB2CF bridge (ours)", lambda h, k: only_cold(Qhat @ Qw[h].sum(0), k))
    crun("CB2CF + semantic (RRF)", lambda h, k: _rrf_top({
        "b": list(only_cold(Qhat @ Qw[h].sum(0), 100)), "s": list(only_cold(emb @ emb[h].mean(0), 100))},
        {"b": 1.0, "s": 0.6}, k))
    log(f"cold-start eval users={len(ch)}")

    meta = dict(trained=time.strftime("%Y-%m-%d"), dataset="MovieLens-25M (ratings>=4, implicit)",
                users=int(n_users), items=int(n_items), interactions=int(len(u)),
                ease_lambda=lam, ease_topk=150, svd_k=128, fusion_weights=w_best,
                embed_model=Config.EMBED_MODEL, protocol="strong generalisation, temporal 80/20 per held-out user",
                n_test_users=N_TEST, n_val_users=N_VAL,
                lang_counts=dict(sorted(((l, sum(1 for r in recs if r.get("lang") == l)) for l in {r.get("lang") for r in recs}),
                                        key=lambda x: -x[1])))
    (DOCS / "results.json").write_text(json.dumps({"meta": meta, "warm": results, "cold": cold_res}, indent=2))
    write_markdown(meta, results, cold_res, len(ch))
    if EVAL_ONLY and (MODELS / "cf_models.npz").exists():
        old = json.loads((MODELS / "cf_meta.json").read_text())
        old.update(fusion_weights=w_best, ease_lambda=lam)
        (MODELS / "cf_meta.json").write_text(json.dumps(old, indent=2))
        log("eval-only: kept existing serving artefacts")
        return
    # ---- save artefacts (trained on ALL users for serving)
    import gc
    del tcache, vcache, X, Xw, lex, lex_tfidf, Qbest, kidx, kval, Qhat, Qw
    gc.collect()
    log("refitting serving models on all users")
    Xall = A.to_csr(u, i, n_users, n_items)
    Xall.data[:] = 1
    Xall.sum_duplicates()
    Xall.data[:] = 1
    Bf = A.ease_fit(Xall, lam=lam)
    eidx, evals = A.topk_sparsify(Bf, k=150)
    del Bf
    Qf, sf = A.puresvd_fit(Xall, k=128)
    Qf = Qf * np.sqrt(sf)[None, :] / np.sqrt(sf).mean()
    brf = A.CB2CF(alpha=5.0).fit(F, Qf)
    popf = np.asarray(Xall.sum(0)).ravel()
    np.savez_compressed(MODELS / "cf_models.npz",
                        tmdb_ids=tmdb.astype(np.int32), ease_idx=eidx.astype(np.int16), ease_val=evals,
                        svd_q=Qf.astype(np.float16), pop=popf.astype(np.int32),
                        bridge_w=brf.W.astype(np.float32), bridge_mu=brf.mu.astype(np.float32),
                        bridge_b=brf.b.astype(np.float32))
    (MODELS / "cf_meta.json").write_text(json.dumps(meta, indent=2))
    log("done")


def _key(hmap, h):
    for x, v in hmap.items():
        if v is h:
            return x
    raise KeyError


def _mmr(ch, w, emb, k, lam=0.7):
    sc, _ = A.rrf(ch, w)
    cand = sorted(sc, key=sc.get, reverse=True)[:60]
    sel = A.mmr(np.array([sc[c] for c in cand]), emb[cand], k, lam=lam)
    return [cand[j] for j in sel]


def _rrf_top(ch, w, k):
    sc, _ = A.rrf(ch, w)
    return sorted(sc, key=sc.get, reverse=True)[:k]


def write_markdown(meta, warm, cold, n_cold_users):
    cols = ["recall@10", "ndcg@10", "precision@10", "f1@10", "hit@10", "mrr@20", "recall@20",
            "coverage@10", "novelty@10", "ils@10", "personalization@10", "gini@10"]
    arrows = {"ils@10": "↓", "gini@10": "↓"}
    lines = ["# SmartCine v2 - Offline Evaluation", "",
             f"Dataset: {meta['dataset']}; {meta['users']:,} users, {meta['items']:,} movies, "
             f"{meta['interactions']:,} positive interactions.  ",
             f"Protocol: {meta['protocol']} ({meta['n_test_users']:,} test users, "
             f"{meta['n_val_users']:,} validation users for hyper-parameter tuning).  ",
             f"Tuned: EASE λ={meta['ease_lambda']:g}; fusion weights {meta['fusion_weights']}.", "",
             "## Warm-start (top-N ranking over the full 10k catalogue)", "",
             "| Model | " + " | ".join(f"{c} {arrows.get(c, '↑')}" for c in cols) + " |",
             "|---|" + "---|" * len(cols)]
    for name, r in warm.items():
        lines.append(f"| {name} | " + " | ".join(f"{r[c]:.4f}" for c in cols) + " |")
    lines += ["", f"## Cold-start (ranking among 10% of movies never seen by the CF models; {n_cold_users:,} users)", "",
              "| Model | recall@10 | ndcg@10 | hit@10 | recall@20 |", "|---|---|---|---|---|"]
    for name, r in cold.items():
        lines.append(f"| {name} | {r['recall@10']:.4f} | {r['ndcg@10']:.4f} | {r['hit@10']:.4f} | {r['recall@20']:.4f} |")
    lines += ["", "Metrics: recall@k = hits / min(k, |targets|); ILS = mean pairwise cosine similarity of "
              "item embeddings inside a list (lower = more diverse); novelty = mean self-information "
              "−log2 p(item); personalization = 1 − mean list overlap between random user pairs; "
              "Gini = exposure inequality across the catalogue."]
    (DOCS / "EVALUATION.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(*[a for a in sys.argv[1:] if not a.startswith("--")][:2])
