"""Build the implicit-feedback matrix used for training from MovieLens-25M.

ratings >= 4.0 are positives; keep the 10k most-interacted movies that have a TMDB id and
users with >= 5 positives. Streams the 25M-row CSV in chunks (fits in ~3 GB RAM).

usage: python scripts/prepare_movielens.py /path/to/ml-25m data/ml25m_implicit.npz
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def main(base, out):
    base = Path(base)
    parts = []
    for ch in pd.read_csv(base / "ratings.csv", chunksize=5_000_000,
                          dtype={"userId": "int32", "movieId": "int32", "rating": "float32", "timestamp": "int64"}):
        ch = ch[ch.rating >= 4.0]
        parts.append(ch[["userId", "movieId", "timestamp"]].astype({"timestamp": "int32"}))
    r = pd.concat(parts, ignore_index=True)
    links = pd.read_csv(base / "links.csv").dropna(subset=["tmdbId"])
    r = r[r.movieId.isin(links.movieId)]
    top = r.movieId.value_counts().index[:10000]
    r = r[r.movieId.isin(top)]
    uc = r.userId.value_counts()
    r = r[r.userId.isin(uc.index[uc >= 5])]
    items = np.array(sorted(r.movieId.unique()))
    users = np.array(sorted(r.userId.unique()))
    u = pd.Series(np.arange(len(users)), index=users).loc[r.userId.values].values.astype(np.int32)
    i = pd.Series(np.arange(len(items)), index=items).loc[r.movieId.values].values.astype(np.int16)
    mv = pd.read_csv(base / "movies.csv").set_index("movieId")
    lk = links.set_index("movieId")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, u=u, i=i, t=r.timestamp.values, movieId=items,
                        tmdbId=lk.loc[items, "tmdbId"].astype(np.int64).values,
                        title=mv.loc[items, "title"].values.astype(str), genres=mv.loc[items, "genres"].values.astype(str))
    print(f"rows={len(r):,} users={len(users):,} items={len(items):,} -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
