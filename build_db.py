import gc
import glob
import os
import random
import shutil
import sqlite3
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "active_data.csv")
DB_PATH = os.path.join(BASE_DIR, "movies.db")
TMP_DB_PATH = os.path.join(BASE_DIR, "movies.db.tmp")
VECTOR_STORE_DIR = os.path.join(BASE_DIR, "vector_store")
CHUNK_SIZE = 25000


def clean_str(val: str | None) -> str | None:
    if val is None:
        return None
    s = val.strip()
    if not s or s.lower() == "nan":
        return None
    return s


def parse_int(val: str | None) -> int | None:
    s = clean_str(val)
    if s is None:
        return None
    try:
        return int(float(s))
    except (ValueError, OverflowError):
        return None


def parse_float(val: str | None) -> float | None:
    s = clean_str(val)
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def normalize_poster(val: str | None) -> str | None:
    s = clean_str(val)
    if s is None:
        return None
    return s if s.startswith("/") else f"/{s}"


def find_artifact(filename: str) -> str:
    candidates = [
        os.path.join(BASE_DIR, filename),
        os.path.join(BASE_DIR, "recommender_artifacts", filename),
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"Could not find {filename} in {BASE_DIR} or {os.path.join(BASE_DIR, 'recommender_artifacts')}"
    )


def find_dual_embeddings() -> str:
    """Locate the Matryoshka dual-embedding archive (e.g. movie_dual_embeddings_512.npz)."""
    patterns = [
        os.path.join(BASE_DIR, "movie_dual_embeddings*.npz"),
        os.path.join(BASE_DIR, "recommender_artifacts", "movie_dual_embeddings*.npz"),
    ]
    matches: list[str] = []
    for pattern in patterns:
        matches.extend(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            "Could not find a movie_dual_embeddings*.npz file in "
            f"{BASE_DIR} or {os.path.join(BASE_DIR, 'recommender_artifacts')}"
        )
    # Prefer the archive with the widest embedding matrix when several exist.
    def _dim(path: str) -> int:
        try:
            with np.load(path) as data:
                return int(data["overview_embeddings"].shape[1])
        except Exception:
            return -1

    return max(sorted(matches), key=_dim)


def build_vector_store(
    total_csv_rows: int,
    vector_to_movie_id_arr: np.ndarray,
    durations_arr: np.ndarray,
) -> dict:
    print("\n--- Building Vector Store Artifacts (dual embedding) ---")
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

    dual_path = find_dual_embeddings()
    tfidf_path = find_artifact("metadata_tfidf.npz")
    qm_path = find_artifact("quality_multiplier.npy")
    m_ids_path = find_artifact("movie_ids.npy")

    print(f"Loading dual embeddings from {dual_path}...")
    with np.load(dual_path) as dual:
        required = {
            "ids",
            "overview_embeddings",
            "has_overview",
            "plot_embeddings",
            "plot_vector_idx",
        }
        missing = required - set(dual.files)
        if missing:
            raise ValueError(
                f"dual embedding archive is missing arrays: {sorted(missing)}"
            )
        ids = np.asarray(dual["ids"])
        overview_embeddings = np.asarray(dual["overview_embeddings"])
        has_overview = np.asarray(dual["has_overview"], dtype=bool)
        plot_embeddings = np.asarray(dual["plot_embeddings"])
        plot_vector_idx = np.asarray(dual["plot_vector_idx"], dtype=np.int32)

    print(f"Loading metadata TF-IDF matrix from {tfidf_path}...")
    metadata_tfidf = sp.load_npz(tfidf_path)

    print(f"Loading quality multiplier from {qm_path}...")
    quality_multiplier = np.load(qm_path)

    print(f"Loading movie IDs from {m_ids_path}...")
    movie_ids = np.load(m_ids_path)

    # 1. Alignment checks
    n_overview = overview_embeddings.shape[0]
    embedding_dim = overview_embeddings.shape[1]
    n_has = len(has_overview)
    n_plot = plot_embeddings.shape[0]
    n_pv = len(plot_vector_idx)
    n_meta = metadata_tfidf.shape[0]
    n_qm = len(quality_multiplier)
    n_mids = len(movie_ids)
    n_dur = len(durations_arr)

    print(
        f"Alignment check: overview={n_overview:,} (D={embedding_dim}), "
        f"has_overview={n_has:,}, plot={n_plot:,}, plot_idx={n_pv:,}, "
        f"meta={n_meta:,}, qm={n_qm:,}, ids={n_mids:,}, dur={n_dur:,}, "
        f"csv_rows={total_csv_rows:,}"
    )

    if not (
        n_overview == n_has == n_meta == n_qm == n_mids == n_dur == total_csv_rows
    ):
        raise ValueError(
            "Row count mismatch! "
            f"overview_embeddings={n_overview}, has_overview={n_has}, "
            f"metadata_tfidf={n_meta}, quality_multiplier={n_qm}, "
            f"movie_ids={n_mids}, durations={n_dur}, total_csv_rows={total_csv_rows}"
        )
    if n_plot != n_pv:
        raise ValueError(
            f"plot_embeddings rows ({n_plot}) != plot_vector_idx length ({n_pv})"
        )
    if plot_embeddings.shape[1] != embedding_dim:
        raise ValueError(
            f"plot embedding dim {plot_embeddings.shape[1]} != overview dim {embedding_dim}"
        )
    if n_pv and (int(plot_vector_idx.min()) < 0 or int(plot_vector_idx.max()) >= total_csv_rows):
        raise ValueError(
            f"plot_vector_idx out of range: [{int(plot_vector_idx.min())}, "
            f"{int(plot_vector_idx.max())}] vs [0, {total_csv_rows - 1}]"
        )

    # 2. ID consistency check
    if ids.dtype.kind == "f" and np.isnan(ids).any():
        if not np.array_equal(ids, np.asarray(movie_ids), equal_nan=True):
            raise ValueError("ID mismatch between dual npz 'ids' and movie_ids.npy!")
    elif not np.array_equal(ids.astype(np.int64), np.asarray(movie_ids).astype(np.int64)):
        diff = np.nonzero(ids.astype(np.int64) != np.asarray(movie_ids).astype(np.int64))[0]
        raise ValueError(
            f"ID mismatch between dual npz 'ids' and movie_ids.npy! "
            f"First mismatched index {diff[0]}: {ids[diff[0]]} vs {movie_ids[diff[0]]}"
        )
    print("Verified ID consistency between dual npz['ids'] and movie_ids.npy.")

    # 3. O(1) plot lookup + duration index
    vector_to_plot_idx = np.full(total_csv_rows, -1, dtype=np.int32)
    vector_to_plot_idx[plot_vector_idx] = np.arange(n_plot, dtype=np.int32)
    if not np.array_equal(vector_to_plot_idx[plot_vector_idx], np.arange(n_plot, dtype=np.int32)):
        raise ValueError("plot_vector_idx contains duplicate entries.")

    # 4. Write fast-loading vector store artifacts
    outputs = [
        ("overview_embeddings.npy", overview_embeddings.astype(np.float16, copy=False)),
        ("has_overview.npy", has_overview),
        ("plot_embeddings.npy", plot_embeddings.astype(np.float16, copy=False)),
        ("plot_vector_idx.npy", plot_vector_idx.astype(np.int32, copy=False)),
        ("vector_to_plot_idx.npy", vector_to_plot_idx),
        ("durations.npy", durations_arr.astype(np.int32, copy=False)),
        ("quality_multiplier.npy", quality_multiplier.astype(np.float32, copy=False)),
        ("vector_to_movie_id.npy", vector_to_movie_id_arr),
    ]
    for name, arr in outputs:
        dst = os.path.join(VECTOR_STORE_DIR, name)
        print(f"Saving {name} to {dst}...")
        np.save(dst, arr)

    dst_tfidf = os.path.join(VECTOR_STORE_DIR, "metadata_tfidf.npz")
    print(f"Saving metadata_tfidf.npz to {dst_tfidf}...")
    sp.save_npz(dst_tfidf, metadata_tfidf)

    # 5. Drop obsolete V1 artifact
    obsolete = os.path.join(VECTOR_STORE_DIR, "story_embeddings.npy")
    if os.path.exists(obsolete):
        os.remove(obsolete)
        print(f"Removed obsolete {obsolete}")

    files = {
        "overview_embeddings.npy": (overview_embeddings.shape, np.float16),
        "has_overview.npy": (has_overview.shape, has_overview.dtype),
        "plot_embeddings.npy": (plot_embeddings.shape, np.float16),
        "plot_vector_idx.npy": (plot_vector_idx.shape, plot_vector_idx.dtype),
        "vector_to_plot_idx.npy": (vector_to_plot_idx.shape, vector_to_plot_idx.dtype),
        "durations.npy": (durations_arr.shape, np.int32),
        "metadata_tfidf.npz": (metadata_tfidf.shape, metadata_tfidf.dtype),
        "quality_multiplier.npy": (quality_multiplier.shape, quality_multiplier.dtype),
        "vector_to_movie_id.npy": (vector_to_movie_id_arr.shape, vector_to_movie_id_arr.dtype),
    }

    return {
        "movie_ids": movie_ids,
        "embedding_dim": embedding_dim,
        "overview_valid_count": int(has_overview.sum()),
        "plot_count": n_plot,
        "files": files,
    }


def build_database() -> None:
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Dataset not found at {CSV_PATH}")

    start_time = time.time()
    if os.path.exists(TMP_DB_PATH):
        os.remove(TMP_DB_PATH)

    conn = sqlite3.connect(TMP_DB_PATH)
    cur = conn.cursor()

    # Fast bulk-load pragmas
    cur.execute("PRAGMA journal_mode = OFF;")
    cur.execute("PRAGMA synchronous = OFF;")
    cur.execute("PRAGMA temp_store = MEMORY;")
    cur.execute("PRAGMA cache_size = -64000;")

    cur.executescript(
        """
        CREATE TABLE movies (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            vector_idx INTEGER UNIQUE NOT NULL,
            tmdb_id INTEGER,
            imdb_id TEXT,
            poster_path TEXT,
            title TEXT NOT NULL,
            release_date TEXT,
            year INTEGER,
            language TEXT,
            genre TEXT,
            genre_cluster_names TEXT,
            [cast] TEXT,
            director TEXT,
            writer TEXT,
            duration INTEGER,
            imdb_rating REAL,
            imdb_voting INTEGER,
            popularity REAL,
            country TEXT,
            overview TEXT,
            plot TEXT,
            tagline TEXT
        );

        CREATE TABLE genres (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            movie_count INTEGER NOT NULL DEFAULT 0
        );

        CREATE TABLE movie_genres (
            genre_id INTEGER NOT NULL,
            movie_id INTEGER NOT NULL,
            PRIMARY KEY (genre_id, movie_id)
        ) WITHOUT ROWID;

        CREATE TABLE movie_recommendations (
            movie_id INTEGER NOT NULL,
            rec_movie_id INTEGER NOT NULL,
            rank INTEGER NOT NULL,
            score REAL NOT NULL,
            story_sim REAL NOT NULL,
            meta_sim REAL NOT NULL,
            PRIMARY KEY (movie_id, rec_movie_id)
        ) WITHOUT ROWID;
        """
    )

    genre_to_id: dict[str, int] = {}
    genre_counts: dict[int, int] = {}
    csv_row_idx = 0
    total_rows = 0
    movie_id_seq = 0
    vector_to_movie_id: list[int] = []
    durations_by_vector: list[int] = []

    insert_movie_sql = """
        INSERT INTO movies (
            id, vector_idx, tmdb_id, imdb_id, poster_path, title, release_date, year,
            language, genre, genre_cluster_names, [cast], director, writer,
            duration, imdb_rating, imdb_voting, popularity, country,
            overview, plot, tagline
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    insert_mg_sql = "INSERT OR IGNORE INTO movie_genres (genre_id, movie_id) VALUES (?, ?)"

    print(f"Reading {CSV_PATH} in chunks of {CHUNK_SIZE}...")
    reader = pd.read_csv(
        CSV_PATH,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
        chunksize=CHUNK_SIZE,
    )

    for chunk_idx, chunk in enumerate(reader, start=1):
        movie_batch = []
        mg_batch = []

        for row in chunk.itertuples(index=False):
            curr_vector_idx = csv_row_idx
            csv_row_idx += 1

            dur_parsed = parse_int(row.duration)
            durations_by_vector.append(
                dur_parsed if dur_parsed is not None and dur_parsed > 0 else -1
            )

            title = clean_str(row.title)
            if not title:
                vector_to_movie_id.append(-1)
                continue

            movie_id_seq += 1
            vector_to_movie_id.append(movie_id_seq)

            release_date = clean_str(row.release_date)
            year = parse_int(row.year)
            if year is None and release_date and len(release_date) >= 4 and release_date[:4].isdigit():
                year = int(release_date[:4])

            genre_raw = clean_str(row.genre)

            movie_batch.append(
                (
                    movie_id_seq,
                    curr_vector_idx,
                    parse_int(row.id),
                    clean_str(row.imdb_id),
                    normalize_poster(row.poster_path),
                    title,
                    release_date,
                    year,
                    clean_str(row.language),
                    genre_raw,
                    clean_str(row.genre_cluster_names),
                    clean_str(row.cast),
                    clean_str(row.director),
                    clean_str(row.writer),
                    dur_parsed,
                    parse_float(row.imdb_rating),
                    parse_int(row.imdb_voting),
                    parse_float(row.popularity),
                    clean_str(row.country),
                    clean_str(row.overview),
                    clean_str(row.plot),
                    clean_str(row.tagline),
                )
            )

            if genre_raw:
                seen_for_movie = set()
                for part in genre_raw.split(","):
                    g_name = part.strip()
                    if not g_name or g_name in seen_for_movie:
                        continue
                    seen_for_movie.add(g_name)
                    g_id = genre_to_id.get(g_name)
                    if g_id is None:
                        g_id = len(genre_to_id) + 1
                        genre_to_id[g_name] = g_id
                        genre_counts[g_id] = 0
                    genre_counts[g_id] += 1
                    mg_batch.append((g_id, movie_id_seq))

        cur.executemany(insert_movie_sql, movie_batch)
        cur.executemany(insert_mg_sql, mg_batch)
        conn.commit()

        total_rows += len(movie_batch)
        print(f"  Chunk {chunk_idx}: {total_rows:,} movies inserted...")

    total_csv_rows = csv_row_idx
    total_inserted = movie_id_seq
    skipped_rows = total_csv_rows - total_inserted
    vector_to_movie_id_arr = np.array(vector_to_movie_id, dtype=np.int64)
    durations_arr = np.array(durations_by_vector, dtype=np.int32)
    if durations_arr.shape[0] != total_csv_rows:
        raise ValueError(
            f"duration index mismatch: {durations_arr.shape[0]} != {total_csv_rows}"
        )

    print(f"Inserting {len(genre_to_id):,} unique genres...")
    genre_rows = [
        (g_id, name, genre_counts[g_id])
        for name, g_id in genre_to_id.items()
    ]
    cur.executemany(
        "INSERT INTO genres (id, name, movie_count) VALUES (?, ?, ?)",
        genre_rows,
    )
    conn.commit()

    print("Creating B-tree indexes...")
    cur.executescript(
        """
        CREATE INDEX idx_movies_year ON movies(year);
        CREATE INDEX idx_movies_rating ON movies(imdb_rating DESC);
        CREATE INDEX idx_movies_votes ON movies(imdb_voting DESC);
        CREATE INDEX idx_movies_popularity ON movies(popularity DESC);
        CREATE INDEX idx_movies_language ON movies(language);
        CREATE INDEX idx_movies_vector_idx ON movies(vector_idx);
        CREATE INDEX idx_movies_tmdb_id ON movies(tmdb_id);
        CREATE INDEX idx_movie_genres_movie ON movie_genres(movie_id);
        CREATE INDEX idx_genres_count ON genres(movie_count DESC);
        CREATE INDEX idx_movie_recs_lookup ON movie_recommendations(movie_id, rank);
        """
    )

    print("Building FTS5 full-text search index...")
    cur.executescript(
        """
        CREATE VIRTUAL TABLE movies_fts USING fts5(
            title,
            director,
            cast,
            writer,
            overview,
            content='movies',
            content_rowid='id',
            tokenize='unicode61'
        );
        INSERT INTO movies_fts(movies_fts) VALUES ('rebuild');
        ANALYZE;
        """
    )
    conn.commit()

    conn.close()
    del cur
    del conn
    gc.collect()

    # Clean up any leftover WAL/SHM files for the temporary database
    for fname in [TMP_DB_PATH + "-wal", TMP_DB_PATH + "-shm"]:
        if os.path.exists(fname):
            try:
                os.remove(fname)
            except Exception:
                pass

    for attempt in range(10):
        try:
            for fname in [DB_PATH + "-wal", DB_PATH + "-shm"]:
                if os.path.exists(fname):
                    try:
                        os.remove(fname)
                    except Exception:
                        pass
            if os.path.exists(DB_PATH):
                os.remove(DB_PATH)
            os.replace(TMP_DB_PATH, DB_PATH)
            break
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(1.0)

    # Switch to WAL on the final DB file for concurrent read performance
    wal_conn = sqlite3.connect(DB_PATH)
    wal_conn.execute("PRAGMA journal_mode = WAL;")
    wal_conn.close()

    elapsed = time.time() - start_time
    size_mb = os.path.getsize(DB_PATH) / (1024 * 1024)
    print(
        f"Done! Built {DB_PATH} ({size_mb:.1f} MB) with {total_inserted:,} movies "
        f"and {len(genre_to_id):,} genres in {elapsed:.1f}s."
    )

    # Build and verify vector store artifacts
    store_meta = build_vector_store(total_csv_rows, vector_to_movie_id_arr, durations_arr)

    # Verification report
    print("\n================ VERIFICATION REPORT ================")
    print(f"Total CSV rows read:        {total_csv_rows:,}")
    print(f"Total inserted SQLite rows: {total_inserted:,}")
    print(f"Skipped rows:               {skipped_rows:,}")
    print("\nVector Store Artifacts:")
    for fname, (shape, dtype) in store_meta["files"].items():
        fpath = os.path.join(VECTOR_STORE_DIR, fname)
        fsize_mb = os.path.getsize(fpath) / (1024 * 1024)
        print(f"  - {fname:24s} shape={str(shape):18s} dtype={str(dtype):10s} size={fsize_mb:7.2f} MB")

    # Spot-check 3 random vector_idx
    print("\nSpot-Check Alignment (SQLite vs movie_ids.npy):")
    verify_conn = sqlite3.connect(DB_PATH)
    verify_conn.row_factory = sqlite3.Row
    movie_ids = store_meta["movie_ids"]

    # Sample 3 random valid vector_idx that were inserted
    inserted_vector_indices = [
        idx for idx, mid in enumerate(vector_to_movie_id) if mid != -1
    ]
    random.seed(int(time.time()))
    sample_v_indices = sorted(random.sample(inserted_vector_indices, 3))

    for sample_vidx in sample_v_indices:
        expected_tmdb_id = movie_ids[sample_vidx]
        row = verify_conn.execute(
            "SELECT id, vector_idx, tmdb_id, title FROM movies WHERE vector_idx = ?",
            (sample_vidx,),
        ).fetchone()

        assert row is not None, f"Row with vector_idx {sample_vidx} not found in SQLite!"
        assert vector_to_movie_id_arr[sample_vidx] == row["id"], (
            f"Mapping mismatch! vector_to_movie_id[{sample_vidx}]={vector_to_movie_id_arr[sample_vidx]} "
            f"vs row id={row['id']}"
        )

        match = (row["tmdb_id"] == int(expected_tmdb_id)) if row["tmdb_id"] is not None else np.isnan(expected_tmdb_id)
        status = "MATCH" if match else "MISMATCH"
        print(
            f"  [{status}] vector_idx={sample_vidx:<6d} | "
            f"SQLite movie.id={row['id']:<6d} | "
            f"SQLite tmdb_id={str(row['tmdb_id']):<8s} | "
            f"movie_ids.npy={expected_tmdb_id:<8.1f} | "
            f"Title='{row['title']}'"
        )
        assert match, f"TMDB ID mismatch at vector_idx {sample_vidx}!"

    verify_conn.close()
    print("=====================================================\n")


if __name__ == "__main__":
    build_database()
