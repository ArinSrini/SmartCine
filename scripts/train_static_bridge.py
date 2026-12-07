"""Train a CB2CF cold-start bridge for a Model2Vec static embedding model (used on small free hosts).

The shipped bridge in models/cf_models.npz maps bge-small-en-v1.5 embeddings to PureSVD factors.
When the app runs with a static model (SMARTCINE_EMBED_MODEL=minishlab/potion-base-8M), the
embedding space differs, so it needs its own bridge, fitted on the same items and factor targets.

usage: python scripts/train_static_bridge.py data/train_content.jsonl [minishlab/potion-base-8M]
writes models/bridge_<model-name>.npz and prints a held-out comparison with the bge bridge
(if data/train_emb.npy from train_and_evaluate.py is present).
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from smartcine.recsys import algorithms as A  # noqa: E402
from smartcine.recsys.embed import Embedder  # noqa: E402
from smartcine.recsys.features import content_features  # noqa: E402
from smartcine.text import semantic_doc  # noqa: E402

RNG = np.random.default_rng(7)


def heldout_cosine(F, Q, frac=0.1):
    """Fit on 90% of items, predict the factors of the other 10%: mean cosine to the true factors."""
    n = len(Q)
    test = RNG.choice(n, int(n * frac), replace=False)
    train = np.setdiff1d(np.arange(n), test)
    br = A.CB2CF(alpha=5.0).fit(F[train], Q[train])
    P, T = br.predict(F[test]), Q[test]
    cos = (P * T).sum(1) / (np.linalg.norm(P, axis=1) * np.linalg.norm(T, axis=1) + 1e-9)
    return float(cos.mean())


def main(content_path, model_name="minishlab/potion-base-8M"):
    z = np.load(ROOT / "models" / "cf_models.npz")
    tmdb_ids, Q = z["tmdb_ids"].astype(np.int64), z["svd_q"].astype(np.float32)
    content = {}
    for line in open(content_path):
        r = json.loads(line)
        if "error" not in r or r.get("title"):
            content[r["id"]] = r
    recs = [content[int(t)] for t in tmdb_ids]
    print(f"{len(recs)} training items, factors {Q.shape}")

    enc = Embedder(model_name, Path.home() / ".cache" / "smartcine")
    emb = enc.encode([semantic_doc(r) for r in recs])
    F = content_features(emb, recs)
    br = A.CB2CF(alpha=5.0).fit(F, Q)
    out = ROOT / "models" / f"bridge_{model_name.split('/')[-1]}.npz"
    np.savez_compressed(out, bridge_w=br.W.astype(np.float32), bridge_mu=br.mu.astype(np.float32),
                        bridge_b=br.b.astype(np.float32), dim=np.int32(emb.shape[1]))
    print("wrote", out.relative_to(ROOT), f"({out.stat().st_size / 1e6:.1f} MB)")

    results = {model_name: heldout_cosine(F, Q)}
    bge = ROOT / "data" / "train_emb.npy"
    if bge.exists():
        results["BAAI/bge-small-en-v1.5"] = heldout_cosine(content_features(np.load(bge), recs), Q)
    results["side features only (no text)"] = heldout_cosine(content_features(np.zeros((len(recs), 1), np.float32), recs), Q)
    for k, v in results.items():
        print(f"held-out cosine(predicted, true factors)  {v:.3f}  {k}")


if __name__ == "__main__":
    main(*sys.argv[1:])
