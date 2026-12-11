# """Hybrid content-based recommendation engine for CineVault.

# Loads the Matryoshka dual-embedding vector store from ``vector_store/`` once at
# startup and serves CPU-fast hybrid (calibrated dual story + metadata) similarity
# queries with a read-through SQLite cache in ``movie_recommendations``.

# Story similarity uses two separate embedding spaces:

# * ``overview_embeddings`` — every film's overview in one uniform space.
# * ``plot_embeddings``     — Wikipedia plots for films with a substantive plot.

# When a query has both texts, the compact plot similarities are affinely
# calibrated onto the overview score scale before blending, so a candidate is not
# rewarded (or punished) merely for having a longer plot paragraph.  A feature-film
# duration guard keeps short films out of feature-length recommendations.
# """

# from __future__ import annotations

# import logging
# import os
# import sqlite3
# import threading
# from typing import Any

# import numpy as np
# import scipy.sparse as sp

# LOG = logging.getLogger("cinevault.recommender")

# DEFAULT_ALPHA = 0.60
# CACHE_POOL = 20
# ALPHA_EPS = 1e-6

# # Feature-film duration guard (minutes).
# FEATURE_MIN_MINUTES = 60
# SHORT_MAX_MINUTES = 45

# # Blend weights when a query carries both an overview and a plot.
# PLOT_BLEND_PLOT = 0.65
# PLOT_BLEND_OVERVIEW = 0.35

# _REC_COLUMNS = """
#     r.rec_movie_id AS id, r.rank AS rank, r.score AS score,
#     r.story_sim AS story_sim, r.meta_sim AS meta_sim,
#     m.title AS title, m.year AS year, m.genre AS genre,
#     m.director AS director, m.[cast] AS cast, m.poster_path AS poster_path,
#     m.imdb_rating AS imdb_rating, m.imdb_voting AS imdb_voting,
#     m.duration AS duration, m.overview AS overview
# """

# _CARD_COLUMNS = """
#     m.id AS id, m.title AS title, m.year AS year, m.genre AS genre,
#     m.director AS director, m.[cast] AS cast, m.poster_path AS poster_path,
#     m.imdb_rating AS imdb_rating, m.imdb_voting AS imdb_voting,
#     m.duration AS duration, m.overview AS overview
# """


# def _round(value: Any, ndigits: int = 6) -> float | None:
#     if value is None:
#         return None
#     try:
#         return round(float(value), ndigits)
#     except (TypeError, ValueError):
#         return None


# class RecommenderEngine:
#     """Singleton-style hybrid recommender loaded once at application start."""

#     def __init__(
#         self,
#         base_dir: str | None = None,
#         vector_dir: str | None = None,
#         db_path: str | None = None,
#     ) -> None:
#         self.base_dir = base_dir or os.path.dirname(os.path.abspath(__file__))
#         self.vector_dir = vector_dir or os.path.join(self.base_dir, "vector_store")
#         self.db_path = db_path or os.path.join(self.base_dir, "movies.db")

#         self.ready: bool = False
#         self.error: str | None = None
#         self.load_ms: float | None = None

#         # Story embeddings
#         self.overview: np.ndarray | None = None      # (N, D) float32
#         self.has_overview: np.ndarray | None = None  # (N,) bool
#         self.plot: np.ndarray | None = None          # (M, D) float32
#         self.plot_vector_idx: np.ndarray | None = None  # (M,) int32
#         self.v2p: np.ndarray | None = None           # (N,) int32, -1 = no plot
#         self.durations: np.ndarray | None = None     # (N,) int32 minutes, -1 = unknown

#         # Metadata / quality / alignment
#         self.meta: sp.csr_matrix | None = None
#         self.qm: np.ndarray | None = None
#         self.v2m: np.ndarray | None = None

#         self._id_to_idx: np.ndarray | None = None
#         self._invalid_mask: np.ndarray | None = None
#         self._short_mask: np.ndarray | None = None
#         self._write_lock = threading.Lock()

#     # ------------------------------------------------------------------ load
#     def load(self) -> bool:
#         import time

#         started = time.perf_counter()
#         try:
#             paths = {
#                 "overview_embeddings.npy": os.path.join(self.vector_dir, "overview_embeddings.npy"),
#                 "has_overview.npy": os.path.join(self.vector_dir, "has_overview.npy"),
#                 "plot_embeddings.npy": os.path.join(self.vector_dir, "plot_embeddings.npy"),
#                 "plot_vector_idx.npy": os.path.join(self.vector_dir, "plot_vector_idx.npy"),
#                 "vector_to_plot_idx.npy": os.path.join(self.vector_dir, "vector_to_plot_idx.npy"),
#                 "durations.npy": os.path.join(self.vector_dir, "durations.npy"),
#                 "metadata_tfidf.npz": os.path.join(self.vector_dir, "metadata_tfidf.npz"),
#                 "quality_multiplier.npy": os.path.join(self.vector_dir, "quality_multiplier.npy"),
#                 "vector_to_movie_id.npy": os.path.join(self.vector_dir, "vector_to_movie_id.npy"),
#             }
#             missing = [name for name, p in paths.items() if not os.path.exists(p)]
#             if missing:
#                 raise FileNotFoundError(
#                     "Missing vector store artefacts: "
#                     + ", ".join(missing)
#                     + ". Run `python build_db.py` first."
#                 )

#             # float32 copies keep BLAS sgemv on the fast path.
#             overview = np.ascontiguousarray(np.load(paths["overview_embeddings.npy"]), dtype=np.float32)
#             has_overview = np.asarray(np.load(paths["has_overview.npy"]), dtype=bool)
#             plot = np.ascontiguousarray(np.load(paths["plot_embeddings.npy"]), dtype=np.float32)
#             plot_vector_idx = np.asarray(np.load(paths["plot_vector_idx.npy"]), dtype=np.int32)
#             v2p = np.asarray(np.load(paths["vector_to_plot_idx.npy"]), dtype=np.int32)
#             durations = np.asarray(np.load(paths["durations.npy"]), dtype=np.int32)

#             meta = sp.load_npz(paths["metadata_tfidf.npz"]).tocsr()
#             qm = np.asarray(np.load(paths["quality_multiplier.npy"]), dtype=np.float32).ravel()
#             v2m = np.asarray(np.load(paths["vector_to_movie_id.npy"]), dtype=np.int64).ravel()

#             if overview.ndim != 2:
#                 raise ValueError(f"overview_embeddings.npy must be 2-D, got {overview.shape}")
#             if plot.ndim != 2:
#                 raise ValueError(f"plot_embeddings.npy must be 2-D, got {plot.shape}")

#             n = overview.shape[0]
#             m = plot.shape[0]
#             dim = overview.shape[1]
#             if not (
#                 has_overview.shape[0] == v2p.shape[0] == durations.shape[0]
#                 == meta.shape[0] == qm.shape[0] == v2m.shape[0] == n
#             ):
#                 raise ValueError(
#                     "Vector store alignment failure: "
#                     f"overview={n}, has_overview={has_overview.shape[0]}, "
#                     f"v2p={v2p.shape[0]}, durations={durations.shape[0]}, "
#                     f"meta={meta.shape[0]}, qm={qm.shape[0]}, v2m={v2m.shape[0]}"
#                 )
#             if plot_vector_idx.shape[0] != m:
#                 raise ValueError(
#                     f"plot rows {m} != plot_vector_idx length {plot_vector_idx.shape[0]}"
#                 )
#             if dim != plot.shape[1]:
#                 raise ValueError(
#                     f"overview dim {dim} != plot dim {plot.shape[1]}"
#                 )

#             self.overview = overview
#             self.has_overview = has_overview
#             self.plot = plot
#             self.plot_vector_idx = plot_vector_idx
#             self.v2p = v2p
#             self.durations = durations
#             self.meta = meta
#             self.qm = qm
#             self.v2m = v2m

#             self._invalid_mask = self.v2m == -1
#             self._short_mask = (self.durations > 0) & (self.durations < SHORT_MAX_MINUTES)

#             max_id = int(self.v2m.max()) if self.v2m.size else 0
#             id_to_idx = np.full(max_id + 1, -1, dtype=np.int64)
#             valid = self.v2m > 0
#             id_to_idx[self.v2m[valid]] = np.nonzero(valid)[0]
#             self._id_to_idx = id_to_idx

#             self.ready = True
#             self.error = None
#             self.load_ms = round((time.perf_counter() - started) * 1000, 1)
#             LOG.info(
#                 "Recommender ready: %s overview vectors x %s dims (%s), %s plots, %.0f ms",
#                 f"{n:,}",
#                 dim,
#                 overview.dtype,
#                 f"{m:,}",
#                 self.load_ms,
#             )
#             return True
#         except Exception as exc:  # noqa: BLE001 - graceful degradation is required
#             self.ready = False
#             self.error = str(exc)
#             self.overview = None
#             self.has_overview = None
#             self.plot = None
#             self.plot_vector_idx = None
#             self.v2p = None
#             self.durations = None
#             self.meta = None
#             self.qm = None
#             self.v2m = None
#             self._id_to_idx = None
#             self._invalid_mask = None
#             self._short_mask = None
#             LOG.warning("Recommender unavailable (%s); falling back to genre similarity.", exc)
#             return False

#     # --------------------------------------------------------------- helpers
#     @property
#     def dim(self) -> int:
#         return int(self.overview.shape[1]) if self.overview is not None else 0

#     def status(self) -> dict[str, Any]:
#         overview_valid = (
#             int(self.has_overview.sum()) if self.has_overview is not None else None
#         )
#         plot_count = int(self.plot.shape[0]) if self.plot is not None else None
#         return {
#             "ready": self.ready,
#             "loaded": self.ready,
#             "vectors": int(self.overview.shape[0]) if self.overview is not None else 0,
#             "dim": self.dim,
#             "embedding_dim": self.dim,
#             "overview_valid_count": overview_valid,
#             "plot_count": plot_count,
#             "load_ms": self.load_ms,
#             "default_alpha": DEFAULT_ALPHA,
#             "error": self.error,
#         }

#     def index_for_movie_id(self, movie_id: int) -> int | None:
#         if not self.ready or self._id_to_idx is None:
#             return None
#         if movie_id < 0 or movie_id >= self._id_to_idx.shape[0]:
#             return None
#         idx = int(self._id_to_idx[movie_id])
#         return None if idx < 0 else idx

#     def _connect(self) -> sqlite3.Connection:
#         conn = sqlite3.connect(self.db_path, timeout=15.0)
#         conn.row_factory = sqlite3.Row
#         conn.execute("PRAGMA busy_timeout = 15000;")
#         return conn

#     @staticmethod
#     def _row_to_item(row: sqlite3.Row) -> dict[str, Any]:
#         keys = set(row.keys())
#         item: dict[str, Any] = {
#             "id": row["id"],
#             "title": row["title"],
#             "year": row["year"],
#             "genre": row["genre"],
#             "director": row["director"],
#             "cast": row["cast"],
#             "poster_path": row["poster_path"],
#             "imdb_rating": _round(row["imdb_rating"], 1),
#             "imdb_voting": row["imdb_voting"],
#             "overview": row["overview"],
#         }
#         if "duration" in keys:
#             item["duration"] = row["duration"]
#         if "score" in keys:
#             item["score"] = _round(row["score"])
#         if "story_sim" in keys:
#             item["story_sim"] = _round(row["story_sim"])
#         if "meta_sim" in keys:
#             item["meta_sim"] = _round(row["meta_sim"])
#         if "rank" in keys:
#             item["rank"] = row["rank"]
#         return item

#     def get_movie_summary(self, movie_id: int) -> dict[str, Any] | None:
#         with self._connect() as conn:
#             row = conn.execute(
#                 f"SELECT {_CARD_COLUMNS}, m.popularity AS popularity FROM movies m WHERE m.id = ?",
#                 (movie_id,),
#             ).fetchone()
#         if row is None:
#             return None
#         item = self._row_to_item(row)
#         item["popularity"] = _round(row["popularity"], 4)
#         return item

#     # --------------------------------------------------------------- scoring
#     def story_weight(self, idx: int, alpha: float) -> float:
#         """Alpha is fully honoured unless the film has neither overview nor plot."""
#         if self.has_overview is None or self.v2p is None:
#             return alpha
#         if 0 <= idx < self.has_overview.shape[0]:
#             if not bool(self.has_overview[idx]) and int(self.v2p[idx]) == -1:
#                 return 0.0
#         return alpha

#     def effective_alpha(self, movie_id: int, alpha: float = DEFAULT_ALPHA) -> float:
#         idx = self.index_for_movie_id(movie_id)
#         if idx is None:
#             return float(alpha)
#         return float(self.story_weight(idx, float(alpha)))

#     def score_batch(
#         self, indices: np.ndarray, alpha: float = DEFAULT_ALPHA
#     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
#         """Score a batch of query vectors against the whole catalogue.

#         Returns ``(scores, s_story, s_meta, eff_alpha)`` where ``scores``,
#         ``s_story`` and ``s_meta`` are ``(B, N)`` float32 and ``eff_alpha`` is
#         ``(B,)``.  Both ``get_similar`` and the offline precomputer call this so
#         single-query and batched results are numerically identical.
#         """
#         assert (
#             self.overview is not None
#             and self.has_overview is not None
#             and self.plot is not None
#             and self.plot_vector_idx is not None
#             and self.v2p is not None
#             and self.durations is not None
#             and self.meta is not None
#             and self.qm is not None
#             and self.v2m is not None
#         )

#         idx_arr = np.asarray(indices, dtype=np.int64).ravel()
#         b = idx_arr.shape[0]
#         n = self.overview.shape[0]
#         ho = self.has_overview
#         pv = self.plot_vector_idx
#         v2p = self.v2p

#         has_ov_q = ho[idx_arr]
#         p_idx_arr = v2p[idx_arr]

#         s_story = np.zeros((b, n), dtype=np.float32)

#         # 1. Base symmetric overview similarity ------------------------------
#         ov_rows = np.nonzero(has_ov_q)[0]
#         if ov_rows.size:
#             s_ov = self.overview[idx_arr[ov_rows]] @ self.overview.T
#             np.maximum(s_ov, 0.0, out=s_ov)
#             s_ov[:, ~ho] = 0.0
#             s_story[ov_rows] = s_ov
#             del s_ov

#         # 2. Plot similarity with affine calibration -------------------------
#         plot_rows = np.nonzero(p_idx_arr != -1)[0]
#         if plot_rows.size:
#             s_plot = self.plot[p_idx_arr[plot_rows]] @ self.plot.T
#             np.maximum(s_plot, 0.0, out=s_plot)

#             both_cand = ho[pv]                     # (M,) candidate has overview too
#             both_idx = np.nonzero(both_cand)[0]
#             rows_with_ov = plot_rows[has_ov_q[plot_rows]]
#             rows_plot_only = plot_rows[~has_ov_q[plot_rows]]

#             if rows_with_ov.size and both_idx.size:
#                 # s_plot rows are ordered like plot_rows; map globals to locals.
#                 local_rows = np.searchsorted(plot_rows, rows_with_ov)
#                 self_pos = np.searchsorted(both_idx, p_idx_arr[rows_with_ov])
#                 arange_r = np.arange(rows_with_ov.shape[0])

#                 ov_at = s_story[np.ix_(rows_with_ov, pv[both_idx])]     # (R, K)
#                 pl_at = s_plot[np.ix_(local_rows, both_idx)]            # (R, K)

#                 # Leave-one-out (exclude the query itself) moments.
#                 ov_sum = ov_at.sum(axis=1, dtype=np.float64) - ov_at[arange_r, self_pos]
#                 pl_sum = pl_at.sum(axis=1, dtype=np.float64) - pl_at[arange_r, self_pos]
#                 ov_sq = np.square(ov_at, dtype=np.float64).sum(axis=1) - np.square(
#                     ov_at[arange_r, self_pos], dtype=np.float64
#                 )
#                 pl_sq = np.square(pl_at, dtype=np.float64).sum(axis=1) - np.square(
#                     pl_at[arange_r, self_pos], dtype=np.float64
#                 )
#                 count = max(1, both_idx.size - 1)
#                 mu_o = ov_sum / count
#                 mu_p = pl_sum / count
#                 var_o = np.maximum(ov_sq / count - mu_o * mu_o, 0.0)
#                 var_p = np.maximum(pl_sq / count - mu_p * mu_p, 0.0)
#                 std_o = np.sqrt(var_o)
#                 std_p = np.sqrt(var_p)

#                 for k, row in enumerate(rows_with_ov):
#                     s_pl = s_plot[local_rows[k]]
#                     if std_p[k] > 1e-6 and std_o[k] > 1e-6:
#                         cal = np.clip(
#                             mu_o[k] + (s_pl - mu_p[k]) * (std_o[k] / std_p[k]), 0.0, 1.0
#                         )
#                     else:
#                         cal = s_pl
#                     ov_vals = s_story[row, pv[both_cand]]
#                     s_story[row, pv[both_cand]] = (
#                         PLOT_BLEND_PLOT * cal[both_cand]
#                         + PLOT_BLEND_OVERVIEW * ov_vals
#                     )
#                     if (~both_cand).any():
#                         s_story[row, pv[~both_cand]] = cal[~both_cand]

#             # Plot-bearing query with no overview: use raw plot sims and rescue
#             # overview-only candidates (there are very few of them) cross-modally.
#             if rows_plot_only.size:
#                 cross_mask = ho & (v2p == -1)
#                 cross_idx = np.nonzero(cross_mask)[0]
#                 cross_ov = self.overview[cross_idx] if cross_idx.size else None
#                 for k, row in enumerate(rows_plot_only):
#                     local = np.searchsorted(plot_rows, row)
#                     s_story[row, pv] = s_plot[local]
#                     if cross_ov is not None:
#                         cross = cross_ov @ self.plot[p_idx_arr[row]]
#                         np.maximum(cross, 0.0, out=cross)
#                         s_story[row, cross_idx] = cross

#             del s_plot

#         # 3. Rare fallback: query has overview but no plot -------------------
#         # Fill plot-only candidates via cross-modal similarity, while leaving
#         # overview-bearing candidates on the symmetric overview scale.
#         ov_only_rows = np.nonzero((~has_ov_q) & (p_idx_arr == -1) & False)[0]  # unused guard
#         ov_only_rows = np.nonzero(has_ov_q & (p_idx_arr == -1))[0]
#         plot_only_cand = ~ho[pv]
#         if ov_only_rows.size and plot_only_cand.any():
#             pv_plot_only = pv[plot_only_cand]
#             cross = self.overview[idx_arr[ov_only_rows]] @ self.plot[plot_only_cand].T
#             np.maximum(cross, 0.0, out=cross)
#             s_story[np.ix_(ov_only_rows, pv_plot_only)] = cross

#         # 4. Metadata + final blend -----------------------------------------
#         s_meta = (self.meta[idx_arr] @ self.meta.T).toarray().astype(np.float32, copy=False)

#         eff_alpha = np.where(has_ov_q | (p_idx_arr != -1), alpha, 0.0).astype(np.float32)
#         scores = (
#             eff_alpha[:, None] * s_story + (1.0 - eff_alpha)[:, None] * s_meta
#         ) * self.qm[None, :]

#         # 5. Masking: self, invalid rows, feature-film duration guard --------
#         scores[np.arange(b), idx_arr] = -1.0
#         if self._invalid_mask is not None and self._invalid_mask.any():
#             scores[:, self._invalid_mask] = -1.0
#         if self._short_mask is not None and self._short_mask.any():
#             feature_rows = np.nonzero(self.durations[idx_arr] >= FEATURE_MIN_MINUTES)[0]
#             if feature_rows.size:
#                 scores[np.ix_(feature_rows, np.nonzero(self._short_mask)[0])] = -1.0

#         return scores, s_story, s_meta, eff_alpha

#     def _score_all(self, idx: int, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
#         scores, s_story, s_meta, _ = self.score_batch(np.array([idx], dtype=np.int64), alpha)
#         return scores[0], s_story[0], s_meta[0]

#     def _top_k(self, scores: np.ndarray, k: int) -> np.ndarray:
#         k = max(1, min(k, scores.shape[0]))
#         part = np.argpartition(scores, -k)[-k:]
#         return part[np.argsort(-scores[part])]

#     # ------------------------------------------------------------ read cache
#     def _read_cache(self, movie_id: int, limit: int) -> list[dict[str, Any]]:
#         with self._connect() as conn:
#             rows = conn.execute(
#                 f"""
#                 SELECT {_REC_COLUMNS}
#                 FROM movie_recommendations r
#                 JOIN movies m ON m.id = r.rec_movie_id
#                 WHERE r.movie_id = ?
#                 ORDER BY r.rank ASC
#                 LIMIT ?
#                 """,
#                 (movie_id, limit),
#             ).fetchall()
#         return [self._row_to_item(r) for r in rows]

#     def _write_cache(self, movie_id: int, items: list[dict[str, Any]]) -> None:
#         rows = [
#             (
#                 movie_id,
#                 item["id"],
#                 rank,
#                 float(item["score"]),
#                 float(item["story_sim"]),
#                 float(item["meta_sim"]),
#             )
#             for rank, item in enumerate(items, start=1)
#         ]
#         if not rows:
#             return
#         with self._write_lock:
#             try:
#                 conn = self._connect()
#                 try:
#                     with conn:  # single WAL-safe transaction
#                         conn.execute(
#                             "DELETE FROM movie_recommendations WHERE movie_id = ?", (movie_id,)
#                         )
#                         conn.executemany(
#                             """
#                             INSERT OR REPLACE INTO movie_recommendations
#                                 (movie_id, rec_movie_id, rank, score, story_sim, meta_sim)
#                             VALUES (?, ?, ?, ?, ?, ?)
#                             """,
#                             rows,
#                         )
#                 finally:
#                     conn.close()
#             except sqlite3.Error as exc:  # pragma: no cover - cache is best effort
#                 LOG.warning("Could not persist recommendation cache for %s: %s", movie_id, exc)

#     def _hydrate(self, ids: list[int]) -> dict[int, sqlite3.Row]:
#         if not ids:
#             return {}
#         placeholders = ",".join("?" for _ in ids)
#         with self._connect() as conn:
#             rows = conn.execute(
#                 f"SELECT {_CARD_COLUMNS} FROM movies m WHERE m.id IN ({placeholders})",
#                 ids,
#             ).fetchall()
#         return {row["id"]: row for row in rows}

#     # ------------------------------------------------------------ public API
#     def get_similar(
#         self,
#         movie_id: int,
#         limit: int = 12,
#         alpha: float = DEFAULT_ALPHA,
#         use_cache: bool = True,
#     ) -> list[dict[str, Any]]:
#         if not self.ready:
#             return []

#         limit = max(1, min(int(limit), 30))
#         alpha = float(min(1.0, max(0.0, alpha)))
#         use_cache = bool(use_cache) and abs(alpha - DEFAULT_ALPHA) < ALPHA_EPS

#         idx = self.index_for_movie_id(movie_id)
#         if idx is None:
#             return []

#         if use_cache:
#             cached = self._read_cache(movie_id, limit)
#             if cached:
#                 return cached

#         pool = max(limit, CACHE_POOL)
#         scores, s_story, s_meta = self._score_all(idx, alpha)
#         top = self._top_k(scores, pool)

#         ids = [int(self.v2m[i]) for i in top if int(self.v2m[i]) > 0]
#         lookup = self._hydrate(ids)
#         assert self.durations is not None

#         items: list[dict[str, Any]] = []
#         for pos, i in enumerate(top):
#             mid = int(self.v2m[i])
#             if mid <= 0:
#                 continue
#             row = lookup.get(mid)
#             if row is None:
#                 continue
#             item = {
#                 "id": row["id"],
#                 "title": row["title"],
#                 "year": row["year"],
#                 "genre": row["genre"],
#                 "director": row["director"],
#                 "cast": row["cast"],
#                 "poster_path": row["poster_path"],
#                 "imdb_rating": _round(row["imdb_rating"], 1),
#                 "imdb_voting": row["imdb_voting"],
#                 "overview": row["overview"],
#                 "duration": int(self.durations[i]) if self.durations[i] > 0 else None,
#                 "score": _round(float(scores[i])),
#                 "story_sim": _round(float(s_story[i])),
#                 "meta_sim": _round(float(s_meta[i])),
#                 "rank": len(items) + 1,
#             }
#             items.append(item)

#         if use_cache and items:
#             self._write_cache(movie_id, items)

#         return items[:limit]

#     def search_by_vector(self, query_vec: np.ndarray, limit: int = 24) -> list[dict[str, Any]]:
#         """Phase-2 hook: nearest films for an arbitrary overview embedding."""
#         if not self.ready:
#             return []
#         query = np.asarray(query_vec, dtype=np.float32).ravel()
#         if query.shape[0] != self.dim:
#             raise ValueError(f"Expected a {self.dim}-dim vector, got {query.shape[0]}")

#         norm = float(np.linalg.norm(query))
#         if norm > 0:
#             query = query / norm

#         assert (
#             self.overview is not None
#             and self.has_overview is not None
#             and self.qm is not None
#         )
#         sims = self.overview @ query
#         np.maximum(sims, 0.0, out=sims)
#         sims[~self.has_overview] = 0.0
#         sims *= self.qm
#         if self._invalid_mask is not None and self._invalid_mask.any():
#             sims[self._invalid_mask] = -1.0

#         top = self._top_k(sims, max(1, min(int(limit), 60)))
#         ids = [int(self.v2m[i]) for i in top if int(self.v2m[i]) > 0]
#         lookup = self._hydrate(ids)

#         results: list[dict[str, Any]] = []
#         for i in top:
#             mid = int(self.v2m[i])
#             row = lookup.get(mid)
#             if row is None:
#                 continue
#             item = self._row_to_item(row)
#             item["score"] = _round(float(sims[i]))
#             results.append(item)
#         return results


# # Module-level singleton, wired up by app.py at startup.
# engine = RecommenderEngine()

"""Hybrid content-based recommendation engine for CineVault.

Loads the dual-embedding vector store from ``vector_store/`` once at startup
and serves CPU-fast hybrid (dual story + metadata) similarity queries with a
read-through SQLite cache in ``movie_recommendations``.

Story similarity uses two separate embedding spaces:

* ``overview_embeddings`` — every film's overview in one uniform space.
* ``plot_embeddings``     — Wikipedia plots for films with a substantive plot.

When both the query and a candidate carry a plot, their raw plot similarity is
blended directly with overview similarity (0.65 plot + 0.35 overview). Queries
lacking a substantive plot use the V1 story-reliability gate (0.45x alpha), and
a feature-film duration guard keeps short films out of feature-length results.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from typing import Any

import numpy as np
import scipy.sparse as sp

LOG = logging.getLogger("cinevault.recommender")

DEFAULT_ALPHA = 0.60
NON_PLOT_ALPHA_SCALE = 0.45
CACHE_POOL = 20
ALPHA_EPS = 1e-6

# Feature-film duration guard (minutes).
FEATURE_MIN_MINUTES = 60
SHORT_MAX_MINUTES = 45

# Blend weights when both query and candidate carry a substantive plot.
PLOT_BLEND_PLOT = 0.65
PLOT_BLEND_OVERVIEW = 0.35

_REC_COLUMNS = """
    r.rec_movie_id AS id, r.rank AS rank, r.score AS score,
    r.story_sim AS story_sim, r.meta_sim AS meta_sim,
    m.title AS title, m.year AS year, m.genre AS genre,
    m.director AS director, m.[cast] AS cast, m.poster_path AS poster_path,
    m.imdb_rating AS imdb_rating, m.imdb_voting AS imdb_voting,
    m.duration AS duration, m.overview AS overview
"""

_CARD_COLUMNS = """
    m.id AS id, m.title AS title, m.year AS year, m.genre AS genre,
    m.director AS director, m.[cast] AS cast, m.poster_path AS poster_path,
    m.imdb_rating AS imdb_rating, m.imdb_voting AS imdb_voting,
    m.duration AS duration, m.overview AS overview
"""


def _round(value: Any, ndigits: int = 6) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), ndigits)
    except (TypeError, ValueError):
        return None


class RecommenderEngine:
    """Singleton-style hybrid recommender loaded once at application start."""

    def __init__(
        self,
        base_dir: str | None = None,
        vector_dir: str | None = None,
        db_path: str | None = None,
    ) -> None:
        self.base_dir = base_dir or os.path.dirname(os.path.abspath(__file__))
        self.vector_dir = vector_dir or os.path.join(self.base_dir, "vector_store")
        self.db_path = db_path or os.path.join(self.base_dir, "movies.db")

        self.ready: bool = False
        self.error: str | None = None
        self.load_ms: float | None = None

        # Story embeddings
        self.overview: np.ndarray | None = None         # (N, D) float32
        self.has_overview: np.ndarray | None = None     # (N,) bool
        self.plot: np.ndarray | None = None             # (M, D) float32
        self.plot_vector_idx: np.ndarray | None = None  # (M,) int32
        self.v2p: np.ndarray | None = None              # (N,) int32, -1 = no plot
        self.durations: np.ndarray | None = None        # (N,) int32 minutes, -1 = unknown

        # Metadata / quality / alignment
        self.meta: sp.csr_matrix | None = None
        self.qm: np.ndarray | None = None
        self.v2m: np.ndarray | None = None

        self._id_to_idx: np.ndarray | None = None
        self._invalid_mask: np.ndarray | None = None
        self._short_mask: np.ndarray | None = None
        self._short_indices: np.ndarray | None = None
        self._write_lock = threading.Lock()

    # ------------------------------------------------------------------ load
    def load(self) -> bool:
        started = time.perf_counter()
        try:
            paths = {
                "overview_embeddings.npy": os.path.join(self.vector_dir, "overview_embeddings.npy"),
                "has_overview.npy": os.path.join(self.vector_dir, "has_overview.npy"),
                "plot_embeddings.npy": os.path.join(self.vector_dir, "plot_embeddings.npy"),
                "plot_vector_idx.npy": os.path.join(self.vector_dir, "plot_vector_idx.npy"),
                "vector_to_plot_idx.npy": os.path.join(self.vector_dir, "vector_to_plot_idx.npy"),
                "durations.npy": os.path.join(self.vector_dir, "durations.npy"),
                "metadata_tfidf.npz": os.path.join(self.vector_dir, "metadata_tfidf.npz"),
                "quality_multiplier.npy": os.path.join(self.vector_dir, "quality_multiplier.npy"),
                "vector_to_movie_id.npy": os.path.join(self.vector_dir, "vector_to_movie_id.npy"),
            }
            missing = [name for name, p in paths.items() if not os.path.exists(p)]
            if missing:
                raise FileNotFoundError(
                    "Missing vector store artefacts: "
                    + ", ".join(missing)
                    + ". Run `python build_db.py` first."
                )

            # float32 copies keep BLAS sgemv/sgemm on the fast path.
            overview = np.ascontiguousarray(np.load(paths["overview_embeddings.npy"]), dtype=np.float32)
            has_overview = np.asarray(np.load(paths["has_overview.npy"]), dtype=bool)
            plot = np.ascontiguousarray(np.load(paths["plot_embeddings.npy"]), dtype=np.float32)
            plot_vector_idx = np.asarray(np.load(paths["plot_vector_idx.npy"]), dtype=np.int32)
            v2p = np.asarray(np.load(paths["vector_to_plot_idx.npy"]), dtype=np.int32)
            durations = np.asarray(np.load(paths["durations.npy"]), dtype=np.int32)

            meta = sp.load_npz(paths["metadata_tfidf.npz"]).tocsr()
            qm = np.asarray(np.load(paths["quality_multiplier.npy"]), dtype=np.float32).ravel()
            v2m = np.asarray(np.load(paths["vector_to_movie_id.npy"]), dtype=np.int64).ravel()

            if overview.ndim != 2:
                raise ValueError(f"overview_embeddings.npy must be 2-D, got {overview.shape}")
            if plot.ndim != 2:
                raise ValueError(f"plot_embeddings.npy must be 2-D, got {plot.shape}")

            n = overview.shape[0]
            m = plot.shape[0]
            dim = overview.shape[1]
            if not (
                has_overview.shape[0] == v2p.shape[0] == durations.shape[0]
                == meta.shape[0] == qm.shape[0] == v2m.shape[0] == n
            ):
                raise ValueError(
                    "Vector store alignment failure: "
                    f"overview={n}, has_overview={has_overview.shape[0]}, "
                    f"v2p={v2p.shape[0]}, durations={durations.shape[0]}, "
                    f"meta={meta.shape[0]}, qm={qm.shape[0]}, v2m={v2m.shape[0]}"
                )
            if plot_vector_idx.shape[0] != m:
                raise ValueError(
                    f"plot rows {m} != plot_vector_idx length {plot_vector_idx.shape[0]}"
                )
            if dim != plot.shape[1]:
                raise ValueError(f"overview dim {dim} != plot dim {plot.shape[1]}")

            self.overview = overview
            self.has_overview = has_overview
            self.plot = plot
            self.plot_vector_idx = plot_vector_idx
            self.v2p = v2p
            self.durations = durations
            self.meta = meta
            self.qm = qm
            self.v2m = v2m

            self._invalid_mask = self.v2m == -1
            self._short_mask = (self.durations > 0) & (self.durations < SHORT_MAX_MINUTES)
            self._short_indices = np.nonzero(self._short_mask)[0]

            max_id = int(self.v2m.max()) if self.v2m.size else 0
            id_to_idx = np.full(max_id + 1, -1, dtype=np.int64)
            valid = self.v2m > 0
            id_to_idx[self.v2m[valid]] = np.nonzero(valid)[0]
            self._id_to_idx = id_to_idx

            self.ready = True
            self.error = None
            self.load_ms = round((time.perf_counter() - started) * 1000, 1)
            LOG.info(
                "Recommender ready: %s overview vectors x %s dims (%s), %s plots, %.0f ms",
                f"{n:,}",
                dim,
                overview.dtype,
                f"{m:,}",
                self.load_ms,
            )
            return True
        except Exception as exc:  # noqa: BLE001 - graceful degradation is required
            self.ready = False
            self.error = str(exc)
            self.overview = None
            self.has_overview = None
            self.plot = None
            self.plot_vector_idx = None
            self.v2p = None
            self.durations = None
            self.meta = None
            self.qm = None
            self.v2m = None
            self._id_to_idx = None
            self._invalid_mask = None
            self._short_mask = None
            self._short_indices = None
            LOG.warning("Recommender unavailable (%s); falling back to genre similarity.", exc)
            return False

    # --------------------------------------------------------------- helpers
    @property
    def dim(self) -> int:
        return int(self.overview.shape[1]) if self.overview is not None else 0

    def status(self) -> dict[str, Any]:
        overview_valid = (
            int(self.has_overview.sum()) if self.has_overview is not None else None
        )
        plot_count = int(self.plot.shape[0]) if self.plot is not None else None
        return {
            "ready": self.ready,
            "loaded": self.ready,
            "vectors": int(self.overview.shape[0]) if self.overview is not None else 0,
            "dim": self.dim,
            "embedding_dim": self.dim,
            "overview_valid_count": overview_valid,
            "plot_count": plot_count,
            "load_ms": self.load_ms,
            "default_alpha": DEFAULT_ALPHA,
            "non_plot_alpha_scale": NON_PLOT_ALPHA_SCALE,
            "error": self.error,
        }

    def index_for_movie_id(self, movie_id: int) -> int | None:
        if not self.ready or self._id_to_idx is None:
            return None
        if movie_id < 0 or movie_id >= self._id_to_idx.shape[0]:
            return None
        idx = int(self._id_to_idx[movie_id])
        return None if idx < 0 else idx

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 15000;")
        return conn

    def clear_cache(self) -> int:
        """Delete all cached entries from movie_recommendations."""
        with self._write_lock:
            conn = self._connect()
            try:
                with conn:
                    cur = conn.execute("DELETE FROM movie_recommendations")
                    return int(cur.rowcount)
            finally:
                conn.close()

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> dict[str, Any]:
        keys = set(row.keys())
        item: dict[str, Any] = {
            "id": row["id"],
            "title": row["title"],
            "year": row["year"],
            "genre": row["genre"],
            "director": row["director"],
            "cast": row["cast"],
            "poster_path": row["poster_path"],
            "imdb_rating": _round(row["imdb_rating"], 1),
            "imdb_voting": row["imdb_voting"],
            "overview": row["overview"],
        }
        if "duration" in keys:
            item["duration"] = row["duration"]
        if "score" in keys:
            item["score"] = _round(row["score"])
        if "story_sim" in keys:
            item["story_sim"] = _round(row["story_sim"])
        if "meta_sim" in keys:
            item["meta_sim"] = _round(row["meta_sim"])
        if "rank" in keys:
            item["rank"] = row["rank"]
        return item

    def get_movie_summary(self, movie_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_CARD_COLUMNS}, m.popularity AS popularity FROM movies m WHERE m.id = ?",
                (movie_id,),
            ).fetchone()
        if row is None:
            return None
        item = self._row_to_item(row)
        item["popularity"] = _round(row["popularity"], 4)
        return item

    # --------------------------------------------------------------- scoring
    def story_weight(self, idx: int, alpha: float) -> float:
        """V1 adaptive story-reliability gate:
        - Substantive plot present -> full alpha
        - Overview only (no plot)  -> alpha * 0.45
        - Neither overview nor plot -> 0.0
        """
        if self.has_overview is None or self.v2p is None:
            return alpha
        if 0 <= idx < self.has_overview.shape[0]:
            has_ov = bool(self.has_overview[idx])
            has_pl = int(self.v2p[idx]) != -1
            if has_pl:
                return alpha
            if has_ov:
                return alpha * NON_PLOT_ALPHA_SCALE
            return 0.0
        return alpha

    def effective_alpha(self, movie_id: int, alpha: float = DEFAULT_ALPHA) -> float:
        idx = self.index_for_movie_id(movie_id)
        if idx is None:
            return float(alpha)
        return float(self.story_weight(idx, float(alpha)))

    def score_batch(
        self, indices: np.ndarray, alpha: float = DEFAULT_ALPHA
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Score a batch of query vectors against the whole catalogue.

        Returns ``(scores, s_story, s_meta, eff_alpha)`` where ``scores``,
        ``s_story`` and ``s_meta`` are ``(B, N)`` float32 and ``eff_alpha`` is
        ``(B,)``. Both ``get_similar`` and ``precompute_recs.py`` call this so
        single-query and batched results are numerically identical.
        """
        assert (
            self.overview is not None
            and self.has_overview is not None
            and self.plot is not None
            and self.plot_vector_idx is not None
            and self.v2p is not None
            and self.durations is not None
            and self.meta is not None
            and self.qm is not None
            and self.v2m is not None
        )

        idx_arr = np.asarray(indices, dtype=np.int64).ravel()
        b = idx_arr.shape[0]
        n = self.overview.shape[0]
        ho = self.has_overview
        pv = self.plot_vector_idx
        v2p = self.v2p

        has_ov_q = ho[idx_arr]
        p_idx_arr = v2p[idx_arr]
        has_pl_q = p_idx_arr != -1

        s_story = np.zeros((b, n), dtype=np.float32)

        # 1. Base raw overview similarity (clipped >= 0, zeroed where ~has_overview)
        ov_rows = np.nonzero(has_ov_q)[0]
        if ov_rows.size:
            s_ov = self.overview[idx_arr[ov_rows]] @ self.overview.T
            np.maximum(s_ov, 0.0, out=s_ov)
            s_ov[:, ~ho] = 0.0
            s_story[ov_rows] = s_ov
            del s_ov

        # 2. Raw dual plot similarity (only when BOTH query and candidate have a plot;
        #    no Z-score/affine calibration and no cross-modal overview @ plot fallback)
        plot_rows = np.nonzero(has_pl_q)[0]
        if plot_rows.size:
            s_plot = self.plot[p_idx_arr[plot_rows]] @ self.plot.T
            np.maximum(s_plot, 0.0, out=s_plot)

            both_cand = ho[pv]
            has_both_cand = bool(both_cand.any())
            has_plot_only_cand = bool((~both_cand).any())
            pv_both = pv[both_cand] if has_both_cand else None
            pv_plot_only = pv[~both_cand] if has_plot_only_cand else None

            for local_r, row in enumerate(plot_rows):
                s_pl = s_plot[local_r]
                if bool(has_ov_q[row]):
                    if has_both_cand:
                        s_story[row, pv_both] = (
                            PLOT_BLEND_PLOT * s_pl[both_cand]
                            + PLOT_BLEND_OVERVIEW * s_story[row, pv_both]
                        )
                    if has_plot_only_cand:
                        s_story[row, pv_plot_only] = s_pl[~both_cand]
                else:
                    s_story[row, pv] = s_pl

            del s_plot

        # 3. Metadata + final blend (exact V1 effective_alpha gating)
        s_meta = (self.meta[idx_arr] @ self.meta.T).toarray().astype(np.float32, copy=False)

        eff_alpha = np.where(
            has_pl_q,
            alpha,
            np.where(has_ov_q, alpha * NON_PLOT_ALPHA_SCALE, 0.0),
        ).astype(np.float32)

        scores = (
            eff_alpha[:, None] * s_story + (1.0 - eff_alpha)[:, None] * s_meta
        ) * self.qm[None, :]

        # 4. Masking: self, invalid rows, feature-film duration guard
        scores[np.arange(b), idx_arr] = -1.0
        if self._invalid_mask is not None and self._invalid_mask.any():
            scores[:, self._invalid_mask] = -1.0
        if self._short_indices is not None and self._short_indices.size:
            feature_rows = np.nonzero(self.durations[idx_arr] >= FEATURE_MIN_MINUTES)[0]
            if feature_rows.size:
                scores[np.ix_(feature_rows, self._short_indices)] = -1.0

        return scores, s_story, s_meta, eff_alpha

    def _score_all(self, idx: int, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        scores, s_story, s_meta, _ = self.score_batch(np.array([idx], dtype=np.int64), alpha)
        return scores[0], s_story[0], s_meta[0]

    def _top_k(self, scores: np.ndarray, k: int) -> np.ndarray:
        k = max(1, min(k, scores.shape[0]))
        part = np.argpartition(scores, -k)[-k:]
        return part[np.argsort(-scores[part])]

    # ------------------------------------------------------------ read cache
    def _read_cache(self, movie_id: int, limit: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_REC_COLUMNS}
                FROM movie_recommendations r
                JOIN movies m ON m.id = r.rec_movie_id
                WHERE r.movie_id = ?
                ORDER BY r.rank ASC
                LIMIT ?
                """,
                (movie_id, limit),
            ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def _write_cache(self, movie_id: int, items: list[dict[str, Any]]) -> None:
        rows = [
            (
                movie_id,
                item["id"],
                rank,
                float(item["score"]),
                float(item["story_sim"]),
                float(item["meta_sim"]),
            )
            for rank, item in enumerate(items, start=1)
        ]
        if not rows:
            return
        with self._write_lock:
            try:
                conn = self._connect()
                try:
                    with conn:  # single WAL-safe transaction
                        conn.execute(
                            "DELETE FROM movie_recommendations WHERE movie_id = ?", (movie_id,)
                        )
                        conn.executemany(
                            """
                            INSERT OR REPLACE INTO movie_recommendations
                                (movie_id, rec_movie_id, rank, score, story_sim, meta_sim)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            rows,
                        )
                finally:
                    conn.close()
            except sqlite3.Error as exc:  # pragma: no cover - cache is best effort
                LOG.warning("Could not persist recommendation cache for %s: %s", movie_id, exc)

    def _hydrate(self, ids: list[int]) -> dict[int, sqlite3.Row]:
        if not ids:
            return {}
        placeholders = ",".join("?" for _ in ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_CARD_COLUMNS} FROM movies m WHERE m.id IN ({placeholders})",
                ids,
            ).fetchall()
        return {row["id"]: row for row in rows}

    # ------------------------------------------------------------ public API
    def get_similar(
        self,
        movie_id: int,
        limit: int = 12,
        alpha: float = DEFAULT_ALPHA,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        if not self.ready:
            return []

        limit = max(1, min(int(limit), 30))
        alpha = float(min(1.0, max(0.0, alpha)))
        use_cache = bool(use_cache) and abs(alpha - DEFAULT_ALPHA) < ALPHA_EPS

        idx = self.index_for_movie_id(movie_id)
        if idx is None:
            return []

        if use_cache:
            cached = self._read_cache(movie_id, limit)
            if cached:
                return cached

        pool = max(limit, CACHE_POOL)
        scores, s_story, s_meta = self._score_all(idx, alpha)
        top = self._top_k(scores, pool)

        ids = [
            int(self.v2m[i])
            for i in top
            if float(scores[i]) >= 0.0 and int(self.v2m[i]) > 0
        ]
        lookup = self._hydrate(ids)
        assert self.durations is not None

        items: list[dict[str, Any]] = []
        for i in top:
            if float(scores[i]) < 0.0:
                continue
            mid = int(self.v2m[i])
            if mid <= 0:
                continue
            row = lookup.get(mid)
            if row is None:
                continue
            item = {
                "id": row["id"],
                "title": row["title"],
                "year": row["year"],
                "genre": row["genre"],
                "director": row["director"],
                "cast": row["cast"],
                "poster_path": row["poster_path"],
                "imdb_rating": _round(row["imdb_rating"], 1),
                "imdb_voting": row["imdb_voting"],
                "overview": row["overview"],
                "duration": int(self.durations[i]) if self.durations[i] > 0 else None,
                "score": _round(float(scores[i])),
                "story_sim": _round(float(s_story[i])),
                "meta_sim": _round(float(s_meta[i])),
                "rank": len(items) + 1,
            }
            items.append(item)

        if use_cache and items:
            self._write_cache(movie_id, items)

        return items[:limit]

    def search_by_vector(self, query_vec: np.ndarray, limit: int = 24) -> list[dict[str, Any]]:
        """Phase-2 hook: nearest films for an arbitrary overview embedding."""
        if not self.ready:
            return []
        query = np.asarray(query_vec, dtype=np.float32).ravel()
        if query.shape[0] != self.dim:
            raise ValueError(f"Expected a {self.dim}-dim vector, got {query.shape[0]}")

        norm = float(np.linalg.norm(query))
        if norm > 0:
            query = query / norm

        assert (
            self.overview is not None
            and self.has_overview is not None
            and self.qm is not None
        )
        sims = self.overview @ query
        np.maximum(sims, 0.0, out=sims)
        sims[~self.has_overview] = 0.0
        sims *= self.qm
        if self._invalid_mask is not None and self._invalid_mask.any():
            sims[self._invalid_mask] = -1.0

        top = self._top_k(sims, max(1, min(int(limit), 60)))
        ids = [
            int(self.v2m[i])
            for i in top
            if float(sims[i]) >= 0.0 and int(self.v2m[i]) > 0
        ]
        lookup = self._hydrate(ids)

        results: list[dict[str, Any]] = []
        for i in top:
            if float(sims[i]) < 0.0:
                continue
            mid = int(self.v2m[i])
            row = lookup.get(mid)
            if row is None:
                continue
            item = self._row_to_item(row)
            item["score"] = _round(float(sims[i]))
            results.append(item)
        return results


# Module-level singleton, wired up by app.py at startup.
engine = RecommenderEngine()