import logging
import os
import random
import re
import sqlite3
from contextlib import asynccontextmanager, contextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from recommender import DEFAULT_ALPHA, engine
from mood_tree import MoodNodeNotFound, MoodTreeEngine, MoodVectorsUnavailable
from story_search import StoryModelError, StorySearchEngine

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
LOG = logging.getLogger("cinevault.app")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "movies.db")
STATIC_DIR = os.path.join(BASE_DIR, "static")

_db_meta: dict[str, int] = {"max_id": 0, "total_movies": 0}

# Lazy: constructing the engine never loads the Qwen weights.
story_engine = StorySearchEngine(engine)
# Loads the tiny precomputed mood vector JSON at startup (zero Qwen at runtime).
mood_engine = MoodTreeEngine(engine)


class StoryRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=1000)
    limit: int = Field(default=16, ge=1, le=30)
    disabled_constraints: list[str] = Field(default_factory=list)


@contextmanager
def get_db():
    if not os.path.exists(DB_PATH):
        raise HTTPException(
            status_code=503,
            detail="movies.db not found. Run `python build_db.py` first.",
        )
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA cache_size = -16000;")
        yield conn
    finally:
        conn.close()


def load_metadata() -> None:
    if os.path.exists(DB_PATH):
        with get_db() as conn:
            row = conn.execute("SELECT MAX(id) AS max_id, COUNT(*) AS cnt FROM movies").fetchone()
            _db_meta["max_id"] = row["max_id"] or 0
            _db_meta["total_movies"] = row["cnt"] or 0


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_metadata()
    engine.load()
    mood_engine.warm_meta()
    yield


app = FastAPI(
    title="CineVault — Local Movie Discovery",
    version="2.0.0",
    lifespan=lifespan,
)


def ensure_meta(conn: sqlite3.Connection) -> tuple[int, int]:
    if _db_meta["max_id"] == 0:
        row = conn.execute("SELECT MAX(id) AS max_id, COUNT(*) AS cnt FROM movies").fetchone()
        _db_meta["max_id"] = row["max_id"] or 0
        _db_meta["total_movies"] = row["cnt"] or 0
    return _db_meta["max_id"], _db_meta["total_movies"]


def row_to_card(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "id": row["id"],
        "title": row["title"],
        "year": row["year"],
        "poster_path": row["poster_path"],
        "imdb_rating": row["imdb_rating"],
        "imdb_voting": row["imdb_voting"],
        "popularity": row["popularity"],
        "duration": row["duration"],
        "language": row["language"],
        "genre": row["genre"],
        "director": row["director"],
    }


def sanitize_fts_query(raw: str) -> str | None:
    # Extract alphanumeric/unicode word tokens, ignoring FTS5 operators
    tokens = re.findall(r"[^\s\"*()^:\-]+", raw.strip())
    if not tokens:
        return None
    # Prefix match on each token for snappy partial search
    return " ".join(f'"{t}"*' for t in tokens[:8])


CARD_COLS = """
    m.id, m.title, m.year, m.poster_path, m.imdb_rating,
    m.imdb_voting, m.popularity, m.duration, m.language, m.genre, m.director
"""

# Curated spotlight thresholds. These keep editorial spotlights recognisable and
# visually rich without touching the recommender's scoring rules.
SPOTLIGHT_MIN_RATING = 7.4
SPOTLIGHT_MIN_VOTES = 25000

# Canonical primary genres surfaced by the Genres hub. The second value is the
# exact name stored in `genres.name`; the movie archive also contains noisy
# Wikipedia artefacts ("drama film", "comedy film", "film based on a novel")
# which are deliberately excluded from this curated list.
PRIMARY_GENRE_PAIRS: tuple[tuple[str, str], ...] = (
    ("Action", "Action"),
    ("Adventure", "Adventure"),
    ("Animation", "Animation"),
    ("Biography", "Biography"),
    ("Comedy", "Comedy"),
    ("Crime", "Crime"),
    ("Documentary", "Documentary"),
    ("Drama", "Drama"),
    ("Family", "Family"),
    ("Fantasy", "Fantasy"),
    ("Film Noir", "film noir"),
    ("History", "History"),
    ("Horror", "Horror"),
    ("Music", "Music"),
    ("Musical", "Musical"),
    ("Mystery", "Mystery"),
    ("Romance", "Romance"),
    ("Science Fiction", "Science Fiction"),
    ("Sport", "Sport"),
    ("Thriller", "Thriller"),
    ("TV Movie", "TV Movie"),
    ("War", "War"),
    ("Western", "Western"),
)

_quality_pool_cache: dict[tuple[float, int, bool, bool], list[int]] = {}
_genre_showcase_cache: dict[str, Any] = {"stamp": None, "payload": None}


def _db_stamp() -> tuple[float, int]:
    try:
        stat = os.stat(DB_PATH)
        return (stat.st_mtime, stat.st_size)
    except OSError:
        return (0.0, 0)


def _quality_pool(
    min_rating: float,
    min_votes: int,
    require_poster: bool = False,
    require_overview: bool = False,
) -> list[int]:
    """Cached id pool for curated / acclaimed random sampling."""
    key = (round(float(min_rating), 2), int(min_votes), bool(require_poster), bool(require_overview))
    cached = _quality_pool_cache.get(key)
    if cached is not None:
        return cached

    wheres = ["COALESCE(m.imdb_rating, 0) >= ?", "COALESCE(m.imdb_voting, 0) >= ?"]
    params: list[Any] = [key[0], key[1]]
    if require_poster:
        wheres.append("m.poster_path IS NOT NULL AND m.poster_path <> ''")
    if require_overview:
        wheres.append("m.overview IS NOT NULL AND m.overview <> ''")
    sql = f"SELECT m.id FROM movies m WHERE {' AND '.join(wheres)}"

    with get_db() as conn:
        ids = [int(r["id"]) for r in conn.execute(sql, params).fetchall()]
    _quality_pool_cache[key] = ids
    return ids


def _card_rows_by_ids(conn: sqlite3.Connection, ids: list[int]) -> list[sqlite3.Row]:
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    return conn.execute(
        f"SELECT {CARD_COLS} FROM movies m WHERE m.id IN ({placeholders})",
        ids,
    ).fetchall()


def _fallback_similar(conn: sqlite3.Connection, movie_id: int, limit: int = 12) -> list[dict[str, Any]]:
    """Legacy genre/director similarity used when the vector store is unavailable."""
    row = conn.execute("SELECT director FROM movies WHERE id = ?", (movie_id,)).fetchone()
    similar: dict[int, dict[str, Any]] = {}

    if row is not None and row["director"]:
        first_dir = row["director"].split(",")[0].strip()
        dir_tokens = re.findall(r"[^\s\"*()^:\-]+", first_dir)
        if dir_tokens:
            fts_dir = " ".join(f'"{t}"' for t in dir_tokens[:5])
            dir_rows = conn.execute(
                f"""
                SELECT {CARD_COLS}
                FROM movies_fts f
                JOIN movies m ON m.id = f.rowid
                WHERE f.director MATCH ? AND m.id != ?
                ORDER BY COALESCE(m.popularity, 0) DESC
                LIMIT 6
                """,
                (fts_dir, movie_id),
            ).fetchall()
            for dr in dir_rows:
                if first_dir.lower() in (dr["director"] or "").lower():
                    similar[dr["id"]] = row_to_card(dr)

    if len(similar) < limit:
        genre_rows = conn.execute(
            """
            SELECT g.id, g.movie_count
            FROM movie_genres mg
            JOIN genres g ON g.id = mg.genre_id
            WHERE mg.movie_id = ?
            ORDER BY g.movie_count ASC
            LIMIT 3
            """,
            (movie_id,),
        ).fetchall()
        if genre_rows:
            g_ids = [gr["id"] for gr in genre_rows]
            ph = ",".join("?" for _ in g_ids)
            sim_rows = conn.execute(
                f"""
                SELECT {CARD_COLS}, COUNT(*) AS shared_cnt
                FROM (
                    SELECT mg.movie_id
                    FROM movie_genres mg
                    WHERE mg.genre_id IN ({ph}) AND mg.movie_id != ?
                    LIMIT 1500
                ) cand
                JOIN movies m ON m.id = cand.movie_id
                GROUP BY m.id
                ORDER BY shared_cnt DESC, COALESCE(m.popularity, 0) DESC
                LIMIT 24
                """,
                (*g_ids, movie_id),
            ).fetchall()
            for sr in sim_rows:
                similar.setdefault(sr["id"], row_to_card(sr))
                if len(similar) >= limit:
                    break

    return list(similar.values())[:limit]


@app.get("/api/health")
def health():
    with get_db() as conn:
        max_id, total = ensure_meta(conn)
    return {
        "ok": True,
        "max_id": max_id,
        "total_movies": total,
        "recommender": engine.status(),
        "story_search": story_engine.status(),
    }


@app.get("/api/genres")
def list_genres(
    limit: int = Query(default=40, ge=1, le=500),
    canonical: bool = Query(default=False),
):
    with get_db() as conn:
        if canonical:
            curated: list[dict[str, Any]] = []
            for display, db_name in PRIMARY_GENRE_PAIRS:
                row = conn.execute(
                    "SELECT movie_count FROM genres WHERE name = ?", (db_name,)
                ).fetchone()
                if row is not None:
                    curated.append(
                        {"name": display, "db_name": db_name, "count": row["movie_count"]}
                    )
            curated.sort(key=lambda item: item["count"], reverse=True)
            return {"genres": curated[:limit]}

        rows = conn.execute(
            """
            SELECT name, movie_count
            FROM genres
            ORDER BY movie_count DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return {
        "genres": [{"name": r["name"], "count": r["movie_count"]} for r in rows]
    }


@app.get("/api/genres/showcase")
def genres_showcase(limit: int = Query(default=40, ge=1, le=64)):
    """Curated primary genres with counts and 3 top-rated poster paths each."""
    stamp = _db_stamp()
    if _genre_showcase_cache["stamp"] == stamp and _genre_showcase_cache["payload"] is not None:
        payload = _genre_showcase_cache["payload"]
        return {"genres": payload[:limit]}

    items: list[dict[str, Any]] = []
    with get_db() as conn:
        for display, db_name in PRIMARY_GENRE_PAIRS:
            row = conn.execute(
                "SELECT id, movie_count FROM genres WHERE name = ?", (db_name,)
            ).fetchone()
            if row is None:
                continue
            poster_rows = conn.execute(
                """
                SELECT m.poster_path
                FROM movie_genres mg
                JOIN movies m ON m.id = mg.movie_id
                WHERE mg.genre_id = ?
                  AND m.poster_path IS NOT NULL
                  AND TRIM(m.poster_path) != ''
                ORDER BY (COALESCE(m.imdb_voting, 0) >= 25000) DESC,
                         (COALESCE(m.imdb_rating, 0) >= 7.0) DESC,
                         COALESCE(m.popularity, 0) DESC,
                         COALESCE(m.imdb_voting, 0) DESC
                LIMIT 3
                """,
                (row["id"],),
            ).fetchall()
            items.append(
                {
                    "name": display,
                    "db_name": db_name,
                    "count": row["movie_count"],
                    "posters": [r["poster_path"] for r in poster_rows],
                }
            )

    items.sort(key=lambda item: item["count"], reverse=True)
    _genre_showcase_cache["stamp"] = stamp
    _genre_showcase_cache["payload"] = items
    return {"genres": items[:limit]}


@app.get("/api/search/suggest")
def search_suggest(
    q: str = Query(..., min_length=1, max_length=160),
    limit: int = Query(default=8, ge=1, le=20),
):
    """Fast live-autocomplete: iconic exact/prefix title matches float to the top."""
    raw = q.strip()
    tokens = re.findall(r"[^\s\"*()^:\-]+", raw)
    if not tokens:
        return {"items": [], "query": raw}

    fts_query = " ".join(f'"{t}"*' for t in tokens[:8])
    needle = raw.lower()
    with get_db() as conn:
        rows = conn.execute(
            f"""
            SELECT {CARD_COLS}
            FROM movies_fts
            JOIN movies m ON m.id = movies_fts.rowid
            WHERE movies_fts MATCH ?
            ORDER BY (
                COALESCE(m.imdb_voting, 0) * 1.0
                + CASE
                    WHEN lower(m.title) = ? THEN 600000
                    WHEN lower(m.title) LIKE ? THEN 250000
                    WHEN lower(m.title) LIKE ? THEN 80000
                    ELSE 0
                  END
            ) DESC,
            COALESCE(m.popularity, 0) DESC,
            COALESCE(m.imdb_rating, 0) DESC
            LIMIT ?
            """,
            (fts_query, needle, f"{needle}%", f"%{needle}%", limit),
        ).fetchall()
    return {"items": [row_to_card(r) for r in rows], "query": raw}


@app.get("/api/languages")
def list_languages(limit: int = Query(default=30, ge=1, le=200)):
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT language, COUNT(*) AS cnt
            FROM movies
            WHERE language IS NOT NULL
            GROUP BY language
            ORDER BY cnt DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return {
        "languages": [{"code": r["language"], "count": r["cnt"]} for r in rows]
    }


@app.get("/api/movies/random")
def random_movies(
    limit: int = Query(default=24, ge=1, le=60),
    acclaimed: bool = Query(default=False),
    min_rating: float | None = Query(default=None, ge=0.0, le=10.0),
    min_votes: int | None = Query(default=None, ge=0),
    require_poster: bool = Query(default=False),
):
    # Curated path: sample from a cached pool of acclaimed films. Defaults stay
    # untouched for backward compatibility (test_api.py relies on them).
    if acclaimed or min_rating is not None or min_votes is not None:
        rating_floor = float(min_rating) if min_rating is not None else float(SPOTLIGHT_MIN_RATING)
        votes_floor = int(min_votes) if min_votes is not None else int(SPOTLIGHT_MIN_VOTES)
        if acclaimed and min_rating is None:
            rating_floor = max(rating_floor, SPOTLIGHT_MIN_RATING)
        if acclaimed and min_votes is None:
            votes_floor = max(votes_floor, SPOTLIGHT_MIN_VOTES)

        pool = _quality_pool(rating_floor, votes_floor, require_poster=require_poster)
        if not pool:
            return {"items": []}
        picked_ids = random.sample(pool, min(limit, len(pool)))
        with get_db() as conn:
            by_id = {r["id"]: r for r in _card_rows_by_ids(conn, picked_ids)}
        rows = [by_id[i] for i in picked_ids if i in by_id]
        return {"items": [row_to_card(r) for r in rows]}

    with get_db() as conn:
        max_id, _ = ensure_meta(conn)
        if max_id == 0:
            return {"items": []}

        # Over-sample via O(1) primary key lookups to prefer visually rich cards
        sample_size = min(max_id, limit * 4)
        candidate_ids = random.sample(range(1, max_id + 1), sample_size)
        placeholders = ",".join("?" for _ in candidate_ids)

        rows = conn.execute(
            f"""
            SELECT {CARD_COLS}
            FROM movies m
            WHERE m.id IN ({placeholders})
            """,
            candidate_ids,
        ).fetchall()

    # Prefer movies with posters and ratings while preserving randomness
    with_poster = [r for r in rows if r["poster_path"]]
    without_poster = [r for r in rows if not r["poster_path"]]
    random.shuffle(with_poster)
    random.shuffle(without_poster)
    picked = (with_poster + without_poster)[:limit]

    return {"items": [row_to_card(r) for r in picked]}


@app.get("/api/movies/spotlight")
def movie_spotlight(exclude: int | None = Query(default=None, ge=1)):
    """Random acclaimed film with a poster + overview for the editorial hero."""
    pool = _quality_pool(
        SPOTLIGHT_MIN_RATING,
        SPOTLIGHT_MIN_VOTES,
        require_poster=True,
        require_overview=True,
    )
    if not pool:
        raise HTTPException(status_code=404, detail="No spotlight movies available")

    candidates = [mid for mid in pool if mid != exclude] or pool
    movie_id = random.choice(candidates)
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT id, poster_path, title, year, language, genre, duration,
                   imdb_rating, imdb_voting, popularity, country, director,
                   overview, tagline
            FROM movies
            WHERE id = ?
            """,
            (movie_id,),
        ).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="Spotlight movie not found")
    return dict(row)


@app.get("/api/movies")
def search_movies(
    q: str | None = Query(default=None),
    genre: str | None = Query(default=None),
    person: str | None = Query(default=None),
    year_min: int | None = Query(default=None, ge=1870, le=2035),
    year_max: int | None = Query(default=None, ge=1870, le=2035),
    rating_min: float | None = Query(default=None, ge=0.0, le=10.0),
    min_votes: int | None = Query(default=None, ge=0),
    max_votes: int | None = Query(default=None, ge=0),
    language: str | None = Query(default=None),
    country: str | None = Query(default=None),
    sort: str = Query(default="popularity"),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=24, ge=1, le=60),
):
    joins: list[str] = []
    wheres: list[str] = []
    params: list[Any] = []

    fts_query = sanitize_fts_query(q) if q else None
    if q and fts_query:
        joins.append("JOIN movies_fts ON movies_fts.rowid = m.id")
        wheres.append("movies_fts MATCH ?")
        params.append(fts_query)

    if person and person.strip():
        p_clean = person.strip()
        p_tokens = re.findall(r"[^\s\"*()^:\-]+", p_clean)
        if p_tokens and not (q and fts_query):
            # Use FTS5 column filter on director/cast/writer for speed, then verify substring
            fts_person = " ".join(f'"{t}"' for t in p_tokens[:6])
            joins.append("JOIN movies_fts pf ON pf.rowid = m.id")
            wheres.append("pf MATCH ?")
            params.append(f"{{director cast writer}} : ({fts_person})")
        like_pat = f"%{p_clean}%"
        wheres.append("(m.director LIKE ? OR m.[cast] LIKE ? OR m.writer LIKE ?)")
        params.extend([like_pat, like_pat, like_pat])

    if genre and genre.strip():
        joins.append("JOIN movie_genres mg ON mg.movie_id = m.id")
        joins.append("JOIN genres g ON g.id = mg.genre_id")
        wheres.append("g.name = ?")
        params.append(genre.strip())

    if year_min is not None:
        wheres.append("m.year >= ?")
        params.append(year_min)
    if year_max is not None:
        wheres.append("m.year <= ?")
        params.append(year_max)
    if rating_min is not None:
        wheres.append("m.imdb_rating >= ?")
        params.append(rating_min)
    if min_votes is not None:
        wheres.append("m.imdb_voting >= ?")
        params.append(min_votes)
    if max_votes is not None:
        wheres.append("m.imdb_voting <= ?")
        params.append(max_votes)
    if language and language.strip():
        wheres.append("m.language = ?")
        params.append(language.strip())
    if country and country.strip():
        wheres.append("m.country LIKE ?")
        params.append(f"%{country.strip()}%")

    join_sql = "\n".join(joins)
    where_sql = f"WHERE {' AND '.join(wheres)}" if wheres else ""

    sort_map = {
        "popularity": "COALESCE(m.popularity, 0) DESC, COALESCE(m.imdb_voting, 0) DESC",
        "rating": "COALESCE(m.imdb_rating, 0) DESC, COALESCE(m.imdb_voting, 0) DESC",
        "votes": "COALESCE(m.imdb_voting, 0) DESC, COALESCE(m.imdb_rating, 0) DESC",
        "year": "COALESCE(m.year, 0) DESC, COALESCE(m.popularity, 0) DESC",
        "hidden": (
            "(COALESCE(m.imdb_rating, 0) * COALESCE(m.imdb_rating, 0)) "
            "/ (1.0 + COALESCE(m.popularity, 0) / 12.0) DESC, "
            "COALESCE(m.imdb_voting, 0) DESC"
        ),
        "random": "RANDOM()",
    }
    order_sql = sort_map.get(sort, sort_map["popularity"])
    offset = (page - 1) * limit

    with get_db() as conn:
        max_id, total_movies = ensure_meta(conn)

        # Fast-path total count when unfiltered or single-genre
        if not wheres:
            total = total_movies
        elif len(wheres) == 1 and genre and not (q or person or year_min or year_max or rating_min or min_votes or language or country):
            g_row = conn.execute("SELECT movie_count FROM genres WHERE name = ?", (genre.strip(),)).fetchone()
            total = g_row["movie_count"] if g_row else 0
        else:
            count_sql = f"SELECT COUNT(*) AS cnt FROM movies m {join_sql} {where_sql}"
            total = conn.execute(count_sql, params).fetchone()["cnt"]

        # Fast-path random sort when unfiltered
        if sort == "random" and not wheres and max_id > 0:
            sample_ids = random.sample(range(1, max_id + 1), min(max_id, limit))
            ph = ",".join("?" for _ in sample_ids)
            rows = conn.execute(
                f"SELECT {CARD_COLS} FROM movies m WHERE m.id IN ({ph})",
                sample_ids,
            ).fetchall()
        else:
            query_sql = f"""
                SELECT {CARD_COLS}
                FROM movies m
                {join_sql}
                {where_sql}
                ORDER BY {order_sql}
                LIMIT ? OFFSET ?
            """
            rows = conn.execute(query_sql, [*params, limit, offset]).fetchall()

    total_pages = max(1, (total + limit - 1) // limit)
    return {
        "items": [row_to_card(r) for r in rows],
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": total_pages,
    }


@app.get("/api/movies/{movie_id}/similar")
def similar_movies(
    movie_id: int,
    limit: int = Query(default=12, ge=1, le=30),
    alpha: float = Query(default=DEFAULT_ALPHA, ge=0.0, le=1.0),
):
    summary = engine.get_movie_summary(movie_id) if engine.ready else None

    if summary is None:
        with get_db() as conn:
            row = conn.execute(
                f"SELECT {CARD_COLS} FROM movies m WHERE m.id = ?", (movie_id,)
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Movie not found")
        summary = row_to_card(row)

    items = engine.get_similar(movie_id, limit=limit, alpha=alpha) if engine.ready else []
    if not items:
        with get_db() as conn:
            items = _fallback_similar(conn, movie_id, limit=limit)

    return {
        "movie": summary,
        "alpha": round(alpha, 4),
        "effective_alpha": round(engine.effective_alpha(movie_id, alpha), 4) if engine.ready else round(alpha, 4),
        "items": items,
    }


@app.get("/api/recommend/multi")
def recommend_multi(
    ids: str = Query(..., description="Comma-separated movie IDs (1 to 5)"),
    mode: str = Query(default="blend"),
    limit: int = Query(default=12, ge=1, le=30),
    alpha: float = Query(default=DEFAULT_ALPHA, ge=0.0, le=1.0),
    exclude_ids: str = Query(default="", description="Comma-separated negative movie IDs (0 to 3)"),
    neg_weight: float = Query(default=0.35, ge=0.0, le=0.8),
):
    if mode not in ("blend", "mix"):
        raise HTTPException(status_code=422, detail="mode must be 'blend' or 'mix'")

    raw_parts = [part.strip() for part in str(ids).split(",") if part.strip()]
    if not raw_parts or len(raw_parts) > 5:
        raise HTTPException(status_code=422, detail="ids must contain 1 to 5 movie IDs")

    parsed: list[int] = []
    for part in raw_parts:
        try:
            movie_id = int(part)
        except ValueError:
            raise HTTPException(status_code=422, detail=f"Invalid movie id: {part}")
        if movie_id <= 0:
            raise HTTPException(status_code=422, detail=f"Invalid movie id: {part}")
        parsed.append(movie_id)

    requested: list[int] = []
    seen: set[int] = set()
    for mid in parsed:
        if mid not in seen:
            seen.add(mid)
            requested.append(mid)
    if len(requested) > 5:
        raise HTTPException(status_code=422, detail="ids must contain 1 to 5 movie IDs")

    raw_exclude = [part.strip() for part in str(exclude_ids or "").split(",") if part.strip()]
    if len(raw_exclude) > 3:
        raise HTTPException(status_code=422, detail="exclude_ids must contain at most 3 movie IDs")
    exclude_requested: list[int] = []
    seen_exclude: set[int] = set()
    for part in raw_exclude:
        try:
            neg_id = int(part)
        except ValueError:
            raise HTTPException(status_code=422, detail=f"Invalid exclude movie id: {part}")
        if neg_id <= 0:
            raise HTTPException(status_code=422, detail=f"Invalid exclude movie id: {part}")
        if neg_id not in seen_exclude:
            seen_exclude.add(neg_id)
            exclude_requested.append(neg_id)
    if len(exclude_requested) > 3:
        raise HTTPException(status_code=422, detail="exclude_ids must contain at most 3 movie IDs")

    with get_db() as conn:
        placeholders = ",".join("?" for _ in requested)
        existing = conn.execute(
            f"SELECT id FROM movies WHERE id IN ({placeholders})",
            requested,
        ).fetchall()
    if not existing:
        raise HTTPException(status_code=404, detail="Movie not found")

    if not engine.ready:
        raise HTTPException(status_code=503, detail="Recommender not ready")

    return engine.get_similar_multi(
        requested,
        mode=mode,
        limit=limit,
        alpha=alpha,
        exclude_movie_ids=exclude_requested or None,
        neg_weight=neg_weight,
    )


@app.get("/api/moods/tree")
def moods_tree():
    return mood_engine.get_tree()


@app.get("/api/moods/{node_id}/movies")
def mood_movies(
    node_id: str,
    limit: int = Query(default=18, ge=1, le=30),
    variant: str = Query(default="balanced"),
    max_duration: int | None = Query(default=None, ge=1, le=600),
):
    if variant not in ("balanced", "hidden_gems", "acclaimed"):
        raise HTTPException(
            status_code=422,
            detail="variant must be 'balanced', 'hidden_gems' or 'acclaimed'",
        )
    try:
        return mood_engine.recommend_for_node(
            node_id, limit=limit, variant=variant, max_duration=max_duration
        )
    except MoodNodeNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except MoodVectorsUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/api/recommend/story")
def recommend_story(payload: StoryRequest):
    if not payload.prompt.strip():
        raise HTTPException(status_code=422, detail="prompt must not be empty")
    if not engine.ready:
        raise HTTPException(status_code=503, detail="Recommender not ready")
    try:
        return story_engine.search(
            payload.prompt,
            limit=payload.limit,
            disabled_constraints=payload.disabled_constraints,
        )
    except StoryModelError as exc:
        LOG.warning("Story search unavailable: %s", exc)
        raise HTTPException(
            status_code=503,
            detail=f"Story search model unavailable: {exc}",
        )


@app.get("/api/movies/{movie_id}")
def get_movie_detail(movie_id: int):
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT id, vector_idx, tmdb_id, imdb_id, poster_path, title, release_date, year,
                   language, genre, genre_cluster_names, [cast], director, writer,
                   duration, imdb_rating, imdb_voting, popularity, country,
                   overview, plot, tagline
            FROM movies
            WHERE id = ?
            """,
            (movie_id,),
        ).fetchone()

        if row is None:
            raise HTTPException(status_code=404, detail="Movie not found")

        movie_data = dict(row)

        similar = engine.get_similar(movie_id, limit=12, alpha=DEFAULT_ALPHA) if engine.ready else []
        if not similar:
            similar = _fallback_similar(conn, movie_id, limit=12)

    movie_data["similar"] = similar
    if engine.ready:
        movie_data["effective_alpha"] = round(
            engine.effective_alpha(movie_id, DEFAULT_ALPHA), 4
        )
    return movie_data


if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _serve_index() -> FileResponse:
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend not found in static/index.html")
    return FileResponse(index_path)


@app.get("/")
@app.get("/movie/{movie_id}")
@app.get("/recommend")
@app.get("/recommend/{movie_id}")
def serve_spa(movie_id: int | None = None):
    return _serve_index()


@app.get("/genres")
@app.get("/genres/{genre_name}")
def serve_genres_spa(genre_name: str | None = None):
    return _serve_index()


@app.get("/story")
def serve_story_spa():
    return _serve_index()


@app.get("/moods")
def serve_moods_spa():
    return _serve_index()
