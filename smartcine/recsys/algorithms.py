"""Recommendation algorithms shared by offline training/evaluation and the live app.

References
----------
EASE^R   : H. Steck, "Embarrassingly Shallow Autoencoders for Sparse Data", WWW 2019.
PureSVD  : P. Cremonesi, Y. Koren, R. Turrin, "Performance of Recommender Algorithms on
           Top-N Recommendation Tasks", RecSys 2010.
CB2CF    : O. Barkan, N. Koenigstein, E. Yogev, O. Katz, "CB2CF: A Neural Multiview
           Content-to-Collaborative Filtering Model for Completely Cold Item
           Recommendations", RecSys 2019.
DPP      : L. Chen, G. Zhang, H. Zhou, "Fast Greedy MAP Inference for Determinantal Point
           Process to Improve Recommendation Diversity", NeurIPS 2018.
MMR      : J. Carbonell, J. Goldstein, "The Use of MMR, Diversity-Based Reranking", SIGIR 1998.
RRF      : G. Cormack, C. Clarke, S. Buettcher, "Reciprocal Rank Fusion outperforms Condorcet
           and individual Rank Learning Methods", SIGIR 2009.
Calibr.  : H. Steck, "Calibrated Recommendations", RecSys 2018.
"""
import numpy as np
import scipy.sparse as sp


# --------------------------------------------------------------------------- EASE
def ease_fit(X, lam=500.0):
    """Closed-form EASE^R. X: users x items (binary, csr). Returns dense B (items x items)
    with zero diagonal. Score for a user history x is  x @ B."""
    G = (X.T @ X).toarray().astype(np.float64)
    di = np.diag_indices(G.shape[0])
    G[di] += lam
    P = np.linalg.inv(G)
    B = P / (-np.diag(P))
    B[di] = 0.0
    return B.astype(np.float32)


def topk_sparsify(B, k=100):
    """Keep the k largest-magnitude weights per row -> (idx int32, val float16)."""
    idx = np.argpartition(-np.abs(B), kth=min(k, B.shape[1] - 1), axis=1)[:, :k]
    val = np.take_along_axis(B, idx, axis=1)
    return idx.astype(np.int32), val.astype(np.float16)


def ease_scores_sparse(hist_idx, hist_w, idx, val, n_items):
    """Score all items for one user from a sparsified EASE matrix."""
    s = np.zeros(n_items, np.float32)
    for i, w in zip(hist_idx, hist_w):
        np.add.at(s, idx[i], w * val[i].astype(np.float32))
    return s


# --------------------------------------------------------------------------- PureSVD
def puresvd_fit(X, k=64, seed=0):
    """PureSVD on the (column-normalised) implicit matrix. Returns item factors Q (items x k)
    so that scores = (x @ Q) @ Q.T."""
    from sklearn.utils.extmath import randomized_svd
    _, s, Vt = randomized_svd(X.astype(np.float32), n_components=k, n_iter=6, random_state=seed)
    return Vt.T.astype(np.float32), s


# --------------------------------------------------------------------------- ItemKNN baseline
def itemknn_fit(X, k=100, shrink=10.0):
    C = (X.T @ X).toarray().astype(np.float32)
    n = np.sqrt(np.diag(C)) + 1e-9
    S = C / (np.outer(n, n) + shrink)
    np.fill_diagonal(S, 0)
    idx, val = topk_sparsify(S, k)
    return idx, val


# --------------------------------------------------------------------------- CB2CF bridge
class CB2CF:
    """Learns f: content features -> collaborative item factors, so brand-new movies
    (no interactions yet, e.g. this week's releases) still get a collaborative embedding.
    A closed-form ridge regressor keeps it interpretable and cheap enough to retrain on
    a laptop; an MLP head can be swapped in via sklearn."""

    def __init__(self, alpha=10.0):
        self.alpha = alpha

    def fit(self, F, Q):
        F = np.asarray(F, np.float64)
        self.mu = F.mean(0)
        Fc = F - self.mu
        A = Fc.T @ Fc + self.alpha * np.eye(F.shape[1])
        self.W = np.linalg.solve(A, Fc.T @ (Q - Q.mean(0))).astype(np.float32)
        self.b = Q.mean(0).astype(np.float32)
        return self

    def predict(self, F):
        return ((np.asarray(F, np.float32) - self.mu.astype(np.float32)) @ self.W) + self.b


# --------------------------------------------------------------------------- fusion
def rrf(rankings, weights=None, k=60):
    """Reciprocal-rank fusion. rankings: {name: [item ids best-first]}.
    Returns (fused dict item->score, contributions dict item->{name: credit})."""
    weights = weights or {}
    score, contrib = {}, {}
    for name, lst in rankings.items():
        w = weights.get(name, 1.0)
        for r, it in enumerate(lst):
            c = w / (k + r + 1)
            score[it] = score.get(it, 0.0) + c
            contrib.setdefault(it, {})[name] = contrib.get(it, {}).get(name, 0.0) + c
    return score, contrib


# --------------------------------------------------------------------------- diversity re-ranking
def dpp_greedy(quality, emb, k, theta=0.7, eps=1e-10):
    """Fast greedy MAP inference for a DPP with kernel L = diag(q) S diag(q)
    (Chen et al., NeurIPS 2018). theta in [0,1] trades relevance (1) vs diversity (0)
    via q' = exp(alpha * q), alpha = theta / (2(1-theta)) as in the paper.
    quality: (n,), emb: (n,d) L2-normalised. Returns selected indices in order."""
    n = len(quality)
    k = min(k, n)
    if n == 0:
        return []
    q = np.asarray(quality, np.float64)
    q = (q - q.min()) / (q.max() - q.min() + 1e-12)
    alpha = theta / (2 * (1 - theta) + 1e-9)
    q = np.exp(alpha * q)
    E = np.asarray(emb, np.float64)
    S = np.clip(E @ E.T, -1, 1)
    S = (S + 1) / 2  # make PSD-friendly, in [0,1]
    L = q[:, None] * S * q[None, :]
    cis = np.zeros((k, n))
    di2 = np.diag(L).copy()
    sel = [int(np.argmax(di2))]
    for t in range(1, k):
        j = sel[-1]
        ci_opt = cis[:t - 1, j]
        di_opt = np.sqrt(max(di2[j], eps))
        e = (L[j, :] - ci_opt @ cis[:t - 1, :]) / di_opt
        cis[t - 1, :] = e
        di2 -= e ** 2
        di2[sel] = -np.inf
        nxt = int(np.argmax(di2))
        if di2[nxt] < eps:
            break
        sel.append(nxt)
    rest = [i for i in np.argsort(-q) if i not in set(sel)]
    return sel + rest[: max(0, k - len(sel))]


def mmr(quality, emb, k, lam=0.7):
    q = np.asarray(quality, np.float64)
    q = (q - q.min()) / (q.max() - q.min() + 1e-12)
    E = np.asarray(emb, np.float64)
    sel, cand = [], list(range(len(q)))
    while cand and len(sel) < k:
        if not sel:
            best = max(cand, key=lambda i: q[i])
        else:
            sims = E[cand] @ E[sel].T
            vals = lam * q[cand] - (1 - lam) * sims.max(1)
            best = cand[int(np.argmax(vals))]
        sel.append(best)
        cand.remove(best)
    return sel


def calibrate(cands, genre_of, target, k, lam=0.5):
    """Steck (2018) calibration: greedily pick items so the list's genre distribution
    stays close (KL) to the user's historical distribution `target`."""
    sel = []
    scores = {c: s for c, s in cands}
    pool = dict(scores)

    def kl(dist):
        eps = 1e-3
        return sum(p * np.log(p / ((1 - eps) * dist.get(g, 0) + eps * p)) for g, p in target.items() if p > 0)

    while pool and len(sel) < k:
        best, bv = None, -1e18
        for c, s in pool.items():
            trial = sel + [c]
            dist = {}
            for t in trial:
                gs = genre_of(t) or ["?"]
                for g in gs:
                    dist[g] = dist.get(g, 0) + 1 / len(gs)
            tot = sum(dist.values())
            dist = {g: v / tot for g, v in dist.items()}
            v = (1 - lam) * sum(scores[t] for t in trial) - lam * kl(dist)
            if v > bv:
                best, bv = c, v
        sel.append(best)
        pool.pop(best)
    return sel


# --------------------------------------------------------------------------- quality prior
def weighted_rating(R, v, C=6.5, m=200):
    """IMDb/Bayesian weighted rating: shrinks low-vote averages towards the global mean C."""
    v = np.asarray(v, np.float64)
    R = np.asarray(R, np.float64)
    return (v / (v + m)) * R + (m / (v + m)) * C


def normalize_rows(M):
    M = np.asarray(M, np.float32)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)


def to_csr(u, i, n_users, n_items):
    return sp.csr_matrix((np.ones(len(u), np.float32), (u, i)), shape=(n_users, n_items))
