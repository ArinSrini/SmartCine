import numpy as np
import scipy.sparse as sp

from smartcine.recsys import algorithms as A
from smartcine.nlp import QueryParser, describe


def toy_matrix():
    # two clusters of co-consumed items: {0,1,2} and {3,4,5}
    rows = []
    for u in range(40):
        base = [0, 1, 2] if u % 2 == 0 else [3, 4, 5]
        rows += [(u, i) for i in base]
    u, i = zip(*rows)
    return A.to_csr(np.array(u), np.array(i), 40, 6)


def test_ease_learns_cooccurrence():
    B = A.ease_fit(toy_matrix(), lam=1.0)
    assert np.allclose(np.diag(B), 0)
    s = np.array([1, 0, 0, 0, 0, 0], np.float32) @ B
    assert s[1] > s[3] and s[2] > s[4]


def test_sparsified_ease_matches_dense_ranking():
    X = toy_matrix()
    B = A.ease_fit(X, lam=1.0)
    idx, val = A.topk_sparsify(B, k=5)
    s = A.ease_scores_sparse([0], [1.0], idx, val, 6)
    assert set(np.argsort(-s)[:2]) == {1, 2}


def test_puresvd_and_bridge():
    X = toy_matrix()
    Q, s = A.puresvd_fit(X, k=2)
    F = np.eye(6, dtype=np.float32)
    br = A.CB2CF(alpha=0.1).fit(F, Q)
    assert np.abs(br.predict(F) - Q).max() < 0.2


def test_rrf_and_dpp():
    sc, contrib = A.rrf({"a": [1, 2, 3], "b": [3, 2, 1]}, {"a": 1.0, "b": 1.0})
    assert set(sc) == {1, 2, 3} and abs(sum(contrib[2].values()) - sc[2]) < 1e-9
    # two near-duplicates + one different item: DPP should not pick both duplicates first
    E = A.normalize_rows(np.array([[1, 0], [0.99, 0.01], [0, 1]], np.float32))
    sel = A.dpp_greedy(np.array([1.0, 0.95, 0.6]), E, 2, theta=0.5)
    assert 2 in sel[:2]


def test_weighted_rating_shrinks_low_votes():
    wr = A.weighted_rating([9.5, 8.0], [3, 5000], C=6.5, m=200)
    assert wr[1] > wr[0]


def test_parser_offline_constraints():
    p = QueryParser(tmdb=None)
    it = p.parse("90s hindi romantic movies rated above 7 no horror under 2 hours")
    assert it.languages == ["hi"] and "Romance" in it.genres and "Horror" in it.exclude_genres
    assert (it.year_from, it.year_to) == (1990, 1999) and it.min_rating == 7 and it.max_runtime == 120
    assert "Hindi" in describe(it)
    assert p.parse("more").kind == "more" and p.parse("hi").kind == "greet"
    it = p.parse("upcoming tamil action")
    assert it.sort == "upcoming" and it.languages == ["ta"]
    it = p.parse("south indian thrillers")
    assert set(it.languages) == {"ta", "te", "ml", "kn"}
