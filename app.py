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

from recommender import DEFAULT_ALPHA, engine

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
LOG = logging.getLogger("cinevault.app")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "movies.db")
STATIC_DIR = os.path.join(BASE_DIR, "static")

_db_meta: dict[str, int] = {"max_id": 0, "total_movies": 0}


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
    }


@app.get("/api/genres")
def list_genres(limit: int = Query(default=40, ge=1, le=500)):
    with get_db() as conn:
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
def random_movies(limit: int = Query(default=24, ge=1, le=60)):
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


@app.get("/api/movies")
def search_movies(
    q: str | None = Query(default=None),
    genre: str | None = Query(default=None),
    person: str | None = Query(default=None),
    year_min: int | None = Query(default=None, ge=1870, le=2035),
    year_max: int | None = Query(default=None, ge=1870, le=2035),
    rating_min: float | None = Query(default=None, ge=0.0, le=10.0),
    min_votes: int | None = Query(default=None, ge=0),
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


@app.get("/")
@app.get("/movie/{movie_id}")
@app.get("/recommend")
@app.get("/recommend/{movie_id}")
def serve_spa(movie_id: int | None = None):
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend not found in static/index.html")
    return FileResponse(index_path)
