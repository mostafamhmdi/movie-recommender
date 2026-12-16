"""Hybrid content-based recommendation engine for CineVault.

Loads the dual-embedding vector store from ``vector_store/`` once at startup
and serves CPU-fast hybrid (dual story + metadata) similarity queries with a
read-through SQLite cache in ``movie_recommendations``.

Scoring rules:
* Dual story similarity:
  - Base raw ``overview`` cosine similarity across all films with a valid overview.
  - When BOTH query and candidate have a substantive Wikipedia ``plot``, blend
    raw plot similarity directly: ``0.65 * s_plot + 0.35 * s_overview``.
* Full ``alpha`` is honoured for every film that has a valid overview or plot
  (no 0.45 non-plot gate); only films with neither text use ``effective_alpha = 0``.
* Feature-film duration guard: queries with ``duration >= 60m`` exclude known
  short films (``0 < duration < 45m``).
* Soft director diversity decay at Top-K selection: starting from the 4th film
  by the query's primary director, its score is multiplied by ``0.80`` before
  final Top-K ranking.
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
CACHE_POOL = 20
ALPHA_EPS = 1e-6

# Feature-film duration guard (minutes).
FEATURE_MIN_MINUTES = 60
SHORT_MAX_MINUTES = 45

# Blend weights when both query and candidate carry a substantive plot.
PLOT_BLEND_PLOT = 0.65
PLOT_BLEND_OVERVIEW = 0.35

# Soft director diversity rule applied during Top-K selection:
# first 3 films by the same primary director keep full score; 4th+ get x0.80.
SAME_DIRECTOR_FREE_SLOTS = 3
SAME_DIRECTOR_DECAY = 0.80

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
        self._primary_dir_ids: np.ndarray | None = None  # (N,) int32, -1 = unknown
        self._write_lock = threading.Lock()

    # ------------------------------------------------------------------ load
    def _load_primary_directors(self, n: int) -> np.ndarray:
        """Build a compact (N,) int32 primary-director ID table from movies.db."""
        dir_ids = np.full(n, -1, dtype=np.int32)
        if not os.path.exists(self.db_path):
            LOG.warning("DB not found at %s; director decay disabled.", self.db_path)
            return dir_ids

        name_to_id: dict[str, int] = {}
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "SELECT vector_idx, director FROM movies "
                    "WHERE vector_idx >= 0 AND director IS NOT NULL"
                )
                for vidx, raw_dir in cur:
                    if not (0 <= vidx < n) or not raw_dir:
                        continue
                    primary = str(raw_dir).split(",")[0].strip().lower()
                    if not primary:
                        continue
                    did = name_to_id.get(primary)
                    if did is None:
                        did = len(name_to_id)
                        name_to_id[primary] = did
                    dir_ids[vidx] = did
        except sqlite3.Error as exc:
            LOG.warning("Could not load primary directors from DB (%s); decay disabled.", exc)
        return dir_ids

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
            self._primary_dir_ids = self._load_primary_directors(n)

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
            self._primary_dir_ids = None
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
            "same_director_free_slots": SAME_DIRECTOR_FREE_SLOTS,
            "same_director_decay": SAME_DIRECTOR_DECAY,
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
        """Full alpha whenever the film has a valid overview or plot; 0.0 if neither."""
        if self.has_overview is None or self.v2p is None:
            return alpha
        if 0 <= idx < self.has_overview.shape[0]:
            if not bool(self.has_overview[idx]) and int(self.v2p[idx]) == -1:
                return 0.0
        return alpha

    def effective_alpha(self, movie_id: int, alpha: float = DEFAULT_ALPHA) -> float:
        idx = self.index_for_movie_id(movie_id)
        if idx is None:
            return float(alpha)
        return float(self.story_weight(idx, float(alpha)))

    def score_batch(
        self,
        indices: np.ndarray,
        alpha: float = DEFAULT_ALPHA,
        apply_quality: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Score a batch of query vectors against the whole catalogue.

        Returns ``(scores, s_story, s_meta, eff_alpha)`` where ``scores``,
        ``s_story`` and ``s_meta`` are ``(B, N)`` float32 and ``eff_alpha`` is
        ``(B,)``. Both ``get_similar`` and ``precompute_recs.py`` call this so
        single-query and batched results are numerically identical. When
        ``apply_quality`` is False, the raw hybrid score is returned before the
        quality multiplier is applied.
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

        # 2. Raw dual plot similarity (only when BOTH query and candidate have a plot)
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

        # 3. Metadata + final blend (full alpha whenever overview or plot exists)
        s_meta = (self.meta[idx_arr] @ self.meta.T).toarray().astype(np.float32, copy=False)

        eff_alpha = np.where(has_ov_q | has_pl_q, alpha, 0.0).astype(np.float32)
        scores = eff_alpha[:, None] * s_story + (1.0 - eff_alpha)[:, None] * s_meta
        if apply_quality:
            scores = scores * self.qm[None, :]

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
        n = scores.shape[0]
        k = max(1, min(k, n))
        if k >= n:
            return np.argsort(-scores)
        part = np.argpartition(scores, -k)[-k:]
        return part[np.argsort(-scores[part])]

    def select_top_k(
        self, row_scores: np.ndarray, query_idx: int, k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select top-K candidates with soft same-director decay.

        The 1st..3rd highest-scoring films by the query's primary director keep
        their full score; the 4th film onward by that same director has its score
        multiplied by ``0.80`` before re-ranking the candidate pool.
        """
        n = row_scores.shape[0]
        k = max(1, min(k, n))

        q_dir = -1
        if self._primary_dir_ids is not None and 0 <= query_idx < self._primary_dir_ids.shape[0]:
            q_dir = int(self._primary_dir_ids[query_idx])

        if q_dir == -1:
            top_idx = self._top_k(row_scores, k)
            return top_idx, row_scores[top_idx]

        # Pull a wider candidate pool so non-same-director films can move up
        # cleanly once 4th+ same-director entries are decayed by 0.80.
        wide_k = min(max(k * 4, 80), n)
        cand_idx = self._top_k(row_scores, wide_k)
        cand_scores = row_scores[cand_idx].astype(np.float32, copy=True)

        assert self._primary_dir_ids is not None
        same_dir_seen = 0
        for pos in range(cand_idx.shape[0]):
            if cand_scores[pos] < 0.0:
                break
            if int(self._primary_dir_ids[cand_idx[pos]]) == q_dir:
                same_dir_seen += 1
                if same_dir_seen > SAME_DIRECTOR_FREE_SLOTS:
                    cand_scores[pos] *= np.float32(SAME_DIRECTOR_DECAY)

        order = np.argsort(-cand_scores, kind="mergesort")[:k]
        return cand_idx[order], cand_scores[order]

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
        top, top_scores = self.select_top_k(scores, idx, pool)

        ids = [
            int(self.v2m[i])
            for i, sc in zip(top, top_scores)
            if float(sc) >= 0.0 and int(self.v2m[i]) > 0
        ]
        lookup = self._hydrate(ids)
        assert self.durations is not None

        items: list[dict[str, Any]] = []
        for i, sc in zip(top, top_scores):
            if float(sc) < 0.0:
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
                "score": _round(float(sc)),
                "story_sim": _round(float(s_story[i])),
                "meta_sim": _round(float(s_meta[i])),
                "rank": len(items) + 1,
            }
            items.append(item)

        if use_cache and items:
            self._write_cache(movie_id, items)

        return items[:limit]

    def get_similar_multi(
        self,
        movie_ids: list[int],
        mode: str = "blend",
        limit: int = 12,
        alpha: float = DEFAULT_ALPHA,
        exclude_movie_ids: list[int] | None = None,
        neg_weight: float = 0.35,
    ) -> dict[str, Any]:
        """Multi-seed hybrid recommendations with optional negative seeds."""
        if mode not in ("blend", "mix"):
            mode = "blend"
        limit = max(1, min(int(limit), 30))
        alpha = float(min(1.0, max(0.0, alpha)))
        neg_weight = float(min(0.8, max(0.0, float(neg_weight))))

        cleaned_ids: list[int] = []
        seen: set[int] = set()
        for raw_id in movie_ids or []:
            try:
                mid = int(raw_id)
            except (TypeError, ValueError):
                continue
            if mid <= 0 or mid in seen:
                continue
            seen.add(mid)
            cleaned_ids.append(mid)
        cleaned_ids = cleaned_ids[:5]

        cleaned_neg_ids: list[int] = []
        seen_neg: set[int] = set()
        for raw_id in exclude_movie_ids or []:
            try:
                mid = int(raw_id)
            except (TypeError, ValueError):
                continue
            if mid <= 0 or mid in seen or mid in seen_neg:
                continue
            seen_neg.add(mid)
            cleaned_neg_ids.append(mid)
        cleaned_neg_ids = cleaned_neg_ids[:3]

        empty = {
            "seeds": [],
            "negative_seeds": [],
            "mode": mode,
            "alpha": round(alpha, 4),
            "neg_weight": round(neg_weight, 4),
            "items": [],
        }
        if not self.ready or not cleaned_ids:
            return empty

        seed_summaries: list[dict[str, Any]] = []
        seed_valid: list[tuple[int, int]] = []
        for mid in cleaned_ids:
            idx = self.index_for_movie_id(mid)
            if idx is None:
                continue
            summary = self.get_movie_summary(mid)
            if summary is None:
                continue
            seed_valid.append((mid, idx))
            seed_summaries.append(summary)

        neg_summaries: list[dict[str, Any]] = []
        neg_valid: list[tuple[int, int]] = []
        for mid in cleaned_neg_ids:
            idx = self.index_for_movie_id(mid)
            if idx is None:
                continue
            summary = self.get_movie_summary(mid)
            if summary is None:
                continue
            neg_valid.append((mid, idx))
            neg_summaries.append(summary)

        if not seed_valid:
            empty["negative_seeds"] = neg_summaries
            return empty

        seed_ids = [mid for mid, _ in seed_valid]
        qidx = np.array([idx for _, idx in seed_valid], dtype=np.int64)
        k = len(seed_ids)
        neg_ids = [mid for mid, _ in neg_valid]
        neg_qidx = np.array([idx for _, idx in neg_valid], dtype=np.int64)
        k_neg = len(neg_ids)
        assert (
            self.overview is not None
            and self.qm is not None
            and self.durations is not None
            and self.v2m is not None
        )
        n = self.overview.shape[0]

        all_qidx = np.concatenate([qidx, neg_qidx]) if k_neg else qidx
        raw_scores, s_story, s_meta, _eff_alpha = self.score_batch(
            all_qidx, alpha=alpha, apply_quality=False
        )

        excluded = np.zeros(n, dtype=bool)
        excluded[all_qidx] = True
        if self._invalid_mask is not None:
            excluded |= self._invalid_mask
        q_durations = self.durations[qidx]
        known = q_durations > 0
        known_count = int(known.sum())
        if (
            known_count > 0
            and self._short_indices is not None
            and self._short_indices.size
        ):
            feature_count = int((q_durations[known] >= FEATURE_MIN_MINUTES).sum())
            if feature_count * 2 >= known_count:
                excluded[self._short_indices] = True

        raw = np.asarray(raw_scores, dtype=np.float32).copy()
        raw[:, excluded] = 0.0
        norm_rows = np.zeros_like(raw, dtype=np.float32)
        for r in range(k + k_neg):
            row_max = float(raw[r].max()) if n else 0.0
            if row_max > 1e-6:
                np.clip(raw[r] / row_max, 0.0, 1.0, out=norm_rows[r])

        pos_norm = norm_rows[:k]
        neg_norm = norm_rows[k:]
        if k == 1:
            pos_agg = pos_norm[0]
        elif mode == "blend":
            eps = 0.02
            pos_agg = np.exp(np.mean(np.log(pos_norm + eps), axis=0)) - eps
            np.clip(pos_agg, 0.0, 1.0, out=pos_agg)
        else:
            pos_agg = 0.70 * pos_norm.max(axis=0) + 0.30 * pos_norm.mean(axis=0)

        if k_neg:
            neg_agg = 0.70 * neg_norm.max(axis=0) + 0.30 * neg_norm.mean(axis=0)
            agg = np.clip(pos_agg - neg_weight * neg_agg, 0.0, 1.0)
        else:
            agg = pos_agg

        final_scores = (agg * self.qm).astype(np.float32, copy=False).copy()
        final_scores[excluded] = -1.0

        wide_k = min(max(limit * 4, 80), n)
        cand_idx = self._top_k(final_scores, wide_k)
        cand_scores = final_scores[cand_idx].astype(np.float32, copy=True)

        input_dirs: set[int] = set()
        if self._primary_dir_ids is not None:
            for qi in qidx:
                q_pos = int(qi)
                if 0 <= q_pos < self._primary_dir_ids.shape[0]:
                    d = int(self._primary_dir_ids[q_pos])
                    if d >= 0:
                        input_dirs.add(d)

        if input_dirs and self._primary_dir_ids is not None:
            dir_seen: dict[int, int] = {}
            for pos in range(cand_idx.shape[0]):
                if cand_scores[pos] < 0.0:
                    break
                d = int(self._primary_dir_ids[cand_idx[pos]])
                if d in input_dirs:
                    dir_seen[d] = dir_seen.get(d, 0) + 1
                    if dir_seen[d] > 2:
                        cand_scores[pos] *= np.float32(SAME_DIRECTOR_DECAY)

        order = np.argsort(-cand_scores, kind="mergesort")[:limit]
        top = cand_idx[order]
        top_scores = cand_scores[order]

        ids = [
            int(self.v2m[i])
            for i, sc in zip(top, top_scores)
            if float(sc) >= 0.0 and int(self.v2m[i]) > 0
        ]
        lookup = self._hydrate(ids)

        items: list[dict[str, Any]] = []
        for i, sc in zip(top, top_scores):
            if float(sc) < 0.0:
                continue
            mid = int(self.v2m[i])
            if mid <= 0:
                continue
            row = lookup.get(mid)
            if row is None:
                continue
            col = int(i)
            norm_col = pos_norm[:, col]
            best_r = int(np.argmax(norm_col))
            if mode == "blend":
                story_val = float(np.mean(s_story[:k, col]))
                meta_val = float(np.mean(s_meta[:k, col]))
            else:
                story_val = float(s_story[best_r, col])
                meta_val = float(s_meta[best_r, col])
            breakdown = [
                {
                    "movie_id": int(seed_ids[r]),
                    "title": seed_summaries[r].get("title"),
                    "score": _round(float(pos_norm[r, col]), 4),
                }
                for r in range(k)
            ]
            negative_breakdown = [
                {
                    "movie_id": int(neg_ids[r]),
                    "title": neg_summaries[r].get("title"),
                    "score": _round(float(neg_norm[r, col]), 4),
                }
                for r in range(k_neg)
            ]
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
                "score": _round(float(sc)),
                "story_sim": _round(story_val),
                "meta_sim": _round(meta_val),
                "rank": len(items) + 1,
                "breakdown": breakdown,
                "negative_breakdown": negative_breakdown,
                "primary_seed_id": int(seed_ids[best_r]),
            }
            items.append(item)

        return {
            "seeds": seed_summaries,
            "negative_seeds": neg_summaries,
            "mode": mode,
            "alpha": round(alpha, 4),
            "neg_weight": round(neg_weight, 4),
            "items": items,
        }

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