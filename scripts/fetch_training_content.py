"""Fetch TMDB content (genres, keywords, cast, crew, overview) for the MovieLens items
used to train the collaborative models. Output is a local JSONL file used only for
offline training of the content->CF cold-start bridge; it is NOT committed.

usage: python scripts/fetch_training_content.py data/ml25m_implicit.npz data/train_content.jsonl
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from smartcine.config import Config  # noqa: E402
from smartcine.tmdb import TMDB, normalize  # noqa: E402


def main(npz, out):
    d = np.load(npz, allow_pickle=True)
    ids = [int(x) for x in d["tmdbId"]]
    done = set()
    outp = Path(out)
    if outp.exists():
        done = {json.loads(l)["id"] for l in outp.open()}
    todo = [i for i in ids if i not in done]
    print(f"{len(todo)} to fetch ({len(done)} cached)")
    api = TMDB(Config, store=None)

    def fetch(mid):
        try:
            m = api.get(f"/movie/{mid}", ttl=0, append_to_response="credits,keywords")
            return normalize(m)
        except Exception as e:  # noqa: BLE001
            return {"id": mid, "error": str(e)[:100]}

    with outp.open("a") as f, ThreadPoolExecutor(6) as ex:
        for n, rec in enumerate(ex.map(fetch, todo)):
            if rec:
                f.write(json.dumps(rec) + "\n")
            if n % 500 == 0:
                print(n, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
