# """Offline precomputation of the CineVault recommendation cache.

# Vectorised batch scoring writes straight into ``movie_recommendations`` so the
# web server can serve similar-film requests with zero CPU work.

# Examples
# --------
#     python precompute_recs.py                        # top 20k popular films
#     python precompute_recs.py --top-popular 50000
#     python precompute_recs.py --all --batch-size 64  # every film (slow)
# """

# from __future__ import annotations

# import argparse
# import sqlite3
# import sys
# import time

# import numpy as np

# from recommender import DEFAULT_ALPHA, RecommenderEngine


# def parse_args() -> argparse.Namespace:
#     parser = argparse.ArgumentParser(
#         description="Precompute hybrid recommendations into movie_recommendations."
#     )
#     parser.add_argument(
#         "--top-popular",
#         type=int,
#         default=20000,
#         help="Precompute for the N most popular films (default: 20000).",
#     )
#     parser.add_argument("--limit", type=int, default=20, help="Recommendations per film.")
#     parser.add_argument("--batch-size", type=int, default=128, help="Query batch size.")
#     parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Story/metadata blend.")
#     parser.add_argument("--all", action="store_true", help="Precompute for every film.")
#     return parser.parse_args()


# def select_movies(db_path: str, top_popular: int, precompute_all: bool) -> list[int]:
#     conn = sqlite3.connect(db_path)
#     try:
#         if precompute_all:
#             rows = conn.execute(
#                 "SELECT id FROM movies WHERE vector_idx >= 0 ORDER BY id"
#             ).fetchall()
#         else:
#             rows = conn.execute(
#                 """
#                 SELECT id FROM movies
#                 WHERE vector_idx >= 0
#                 ORDER BY COALESCE(popularity, 0) DESC,
#                          COALESCE(imdb_voting, 0) DESC
#                 LIMIT ?
#                 """,
#                 (max(1, top_popular),),
#             ).fetchall()
#     finally:
#         conn.close()
#     return [int(r[0]) for r in rows]


# def main() -> int:
#     args = parse_args()
#     alpha = float(min(1.0, max(0.0, args.alpha)))
#     limit = max(1, min(int(args.limit), 50))
#     batch_size = max(8, int(args.batch_size))

#     print("Loading recommender artefacts...")
#     engine = RecommenderEngine()
#     if not engine.load():
#         print(f"ERROR: recommender unavailable: {engine.error}", file=sys.stderr)
#         return 1

#     movie_ids = select_movies(engine.db_path, args.top_popular, args.all)
#     total = len(movie_ids)
#     if not total:
#         print("No eligible movies found (is movies.db built?).", file=sys.stderr)
#         return 1

#     print(
#         f"Precomputing {limit} recommendations for {total:,} films "
#         f"(alpha={alpha:.2f}, batch={batch_size})..."
#     )

#     assert engine.meta is not None and engine.qm is not None and engine.v2m is not None
#     v2m = engine.v2m

#     have = np.array([engine.index_for_movie_id(mid) for mid in movie_ids], dtype=np.int64)

#     conn = sqlite3.connect(engine.db_path, timeout=30.0)
#     conn.execute("PRAGMA busy_timeout = 30000;")
#     conn.execute("PRAGMA synchronous = NORMAL;")

#     insert_sql = """
#         INSERT OR REPLACE INTO movie_recommendations
#             (movie_id, rec_movie_id, rank, score, story_sim, meta_sim)
#         VALUES (?, ?, ?, ?, ?, ?)
#     """

#     started = time.perf_counter()
#     written = 0

#     try:
#         for start in range(0, total, batch_size):
#             batch_movie_ids = movie_ids[start : start + batch_size]
#             qidx = have[start : start + batch_size]

#             # Shared scoring path guarantees numerical parity with get_similar().
#             scores, s_story, s_meta, _ = engine.score_batch(qidx, alpha)

#             k = min(limit, scores.shape[1])
#             part = np.argpartition(scores, -k, axis=1)[:, -k:]

#             payload: list[tuple] = []
#             for r in range(qidx.shape[0]):
#                 cand = part[r]
#                 order = cand[np.argsort(-scores[r, cand])]
#                 movie_id = int(batch_movie_ids[r])
#                 for rank, col in enumerate(order, start=1):
#                     rec_id = int(v2m[col])
#                     if rec_id <= 0:
#                         continue
#                     payload.append(
#                         (
#                             movie_id,
#                             rec_id,
#                             rank,
#                             float(scores[r, col]),
#                             float(s_story[r, col]),
#                             float(s_meta[r, col]),
#                         )
#                     )

#             with conn:
#                 conn.executemany(insert_sql, payload)

#             written += len(batch_movie_ids)
#             elapsed = time.perf_counter() - started
#             rate = written / elapsed if elapsed else 0
#             eta = (total - written) / rate if rate else 0
#             print(
#                 f"  {written:,}/{total:,} films "
#                 f"({written / total * 100:5.1f}%)  "
#                 f"{rate:,.0f} films/s  ETA {eta:,.0f}s",
#                 flush=True,
#             )
#     finally:
#         conn.close()

#     elapsed = time.perf_counter() - started
#     print(
#         f"\nDone. Cached recommendations for {written:,} films in {elapsed:.1f}s "
#         f"({written / elapsed:,.0f} films/s)."
#     )
#     return 0


# if __name__ == "__main__":
#     raise SystemExit(main())


"""Offline precomputation of the CineVault recommendation cache.

Vectorised batch scoring writes straight into ``movie_recommendations`` so the
web server can serve similar-film requests with zero CPU work.

Examples
--------
    python precompute_recs.py --clear-cache          # wipe stale cache & precompute top 20k
    python precompute_recs.py --top-popular 50000
    python precompute_recs.py --all --batch-size 64  # every film (slow)
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time

import numpy as np

from recommender import DEFAULT_ALPHA, RecommenderEngine


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute hybrid recommendations into movie_recommendations."
    )
    parser.add_argument(
        "--top-popular",
        type=int,
        default=20000,
        help="Precompute for the N most popular films (default: 20000).",
    )
    parser.add_argument("--limit", type=int, default=20, help="Recommendations per film.")
    parser.add_argument("--batch-size", type=int, default=128, help="Query batch size.")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Story/metadata blend.")
    parser.add_argument("--all", action="store_true", help="Precompute for every film.")
    parser.add_argument(
        "--clear-cache",
        action="store_true",
        help="Clear existing rows in movie_recommendations before precomputing.",
    )
    return parser.parse_args()


def select_movies(db_path: str, top_popular: int, precompute_all: bool) -> list[int]:
    conn = sqlite3.connect(db_path)
    try:
        if precompute_all:
            rows = conn.execute(
                "SELECT id FROM movies WHERE vector_idx >= 0 ORDER BY id"
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id FROM movies
                WHERE vector_idx >= 0
                ORDER BY COALESCE(popularity, 0) DESC,
                         COALESCE(imdb_voting, 0) DESC
                LIMIT ?
                """,
                (max(1, top_popular),),
            ).fetchall()
    finally:
        conn.close()
    return [int(r[0]) for r in rows]


def main() -> int:
    args = parse_args()
    alpha = float(min(1.0, max(0.0, args.alpha)))
    limit = max(1, min(int(args.limit), 50))
    batch_size = max(8, int(args.batch_size))

    print("Loading recommender artefacts...")
    engine = RecommenderEngine()
    if not engine.load():
        print(f"ERROR: recommender unavailable: {engine.error}", file=sys.stderr)
        return 1

    if args.clear_cache:
        deleted = engine.clear_cache()
        print(f"Cleared {deleted:,} stale rows from movie_recommendations.")

    raw_movie_ids = select_movies(engine.db_path, args.top_popular, args.all)
    pairs: list[tuple[int, int]] = []
    for mid in raw_movie_ids:
        vidx = engine.index_for_movie_id(mid)
        if vidx is not None:
            pairs.append((mid, vidx))

    total = len(pairs)
    if not total:
        print("No eligible movies found (is movies.db built?).", file=sys.stderr)
        return 1

    movie_ids = [mid for mid, _ in pairs]
    have = np.array([vidx for _, vidx in pairs], dtype=np.int64)

    print(
        f"Precomputing {limit} recommendations for {total:,} films "
        f"(alpha={alpha:.2f}, batch={batch_size})..."
    )

    assert engine.meta is not None and engine.qm is not None and engine.v2m is not None
    v2m = engine.v2m

    conn = sqlite3.connect(engine.db_path, timeout=30.0)
    conn.execute("PRAGMA busy_timeout = 30000;")
    conn.execute("PRAGMA synchronous = NORMAL;")

    insert_sql = """
        INSERT OR REPLACE INTO movie_recommendations
            (movie_id, rec_movie_id, rank, score, story_sim, meta_sim)
        VALUES (?, ?, ?, ?, ?, ?)
    """

    started = time.perf_counter()
    written = 0

    try:
        for start in range(0, total, batch_size):
            batch_movie_ids = movie_ids[start : start + batch_size]
            qidx = have[start : start + batch_size]

            # Shared scoring path guarantees numerical parity with get_similar().
            scores, s_story, s_meta, _ = engine.score_batch(qidx, alpha)

            k = min(limit, scores.shape[1])
            part = np.argpartition(scores, -k, axis=1)[:, -k:]

            payload: list[tuple] = []
            for r in range(qidx.shape[0]):
                cand = part[r]
                order = cand[np.argsort(-scores[r, cand])]
                movie_id = int(batch_movie_ids[r])
                rank = 0
                for col in order:
                    if float(scores[r, col]) < 0.0:
                        continue
                    rec_id = int(v2m[col])
                    if rec_id <= 0:
                        continue
                    rank += 1
                    payload.append(
                        (
                            movie_id,
                            rec_id,
                            rank,
                            float(scores[r, col]),
                            float(s_story[r, col]),
                            float(s_meta[r, col]),
                        )
                    )

            with conn:
                conn.executemany(insert_sql, payload)

            written += len(batch_movie_ids)
            elapsed = time.perf_counter() - started
            rate = written / elapsed if elapsed else 0.0
            eta = (total - written) / rate if rate else 0.0
            print(
                f"  {written:,}/{total:,} films "
                f"({written / total * 100:5.1f}%)  "
                f"{rate:,.0f} films/s  ETA {eta:,.0f}s",
                flush=True,
            )
    finally:
        conn.close()

    elapsed = time.perf_counter() - started
    rate = written / elapsed if elapsed else 0.0
    print(
        f"\nDone. Cached recommendations for {written:,} films in {elapsed:.1f}s "
        f"({rate:,.0f} films/s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())