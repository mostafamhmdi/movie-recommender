"""Rebuild metadata_tfidf.npz and quality_multiplier.npy (Phase 1 fixes).

Fixes applied:
1. Removes post-hstack row-wise L2 normalization (eliminates the 0.591 bug where
   obscure films with empty director/cast/writer blocks got a ~70% genre boost).
   Divides the stacked weighted matrix by the constant theoretical max norm instead.
2. Drops `genre_cluster_names` from the genre block so `[P]` and `[O]` movies
   share an identical genre feature space.
3. Replaces the overly flat quality multiplier with a vote-confidence logistic
   curve + asymmetric Bayesian rating shrinkage (range ~0.66 to ~1.14).

Writes verified artefacts directly to `vector_store/` (and `recommender_artifacts/`
if present) without requiring a full SQLite rebuild.
"""

from __future__ import annotations

import os
import re
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_CSV = os.path.join(BASE_DIR, "active_data.csv")
VECTOR_DIR = os.path.join(BASE_DIR, "vector_store")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "recommender_artifacts")


def to_slug(text: str) -> str:
    return re.sub(r"[^\w]+", "_", str(text).strip().lower()).strip("_")


def split_items(val, max_items: int | None = None) -> list[str]:
    if pd.isna(val):
        return []
    items = [x.strip() for x in re.split(r"[,|]", str(val)) if x.strip()]
    return items[:max_items] if max_items else items


def build_genre_docs(frame: pd.DataFrame) -> list[str]:
    """Pure genre tokens only (genre_cluster_names intentionally excluded)."""
    docs: list[str] = []
    g1 = frame["genre"] if "genre" in frame.columns else [np.nan] * len(frame)
    g2 = frame["2nd genre"] if "2nd genre" in frame.columns else [np.nan] * len(frame)

    for v1, v2 in zip(g1, g2):
        toks: set[str] = set()
        for item in split_items(v1) + split_items(v2):
            slug = to_slug(item)
            if slug:
                toks.add(f"gen_{slug}")
        docs.append(" ".join(sorted(toks)))
    return docs


def build_director_docs(frame: pd.DataFrame) -> list[str]:
    return [
        " ".join(f"dir_{to_slug(x)}" for x in split_items(v, max_items=2) if to_slug(x))
        for v in frame["director"]
    ]


def build_cast_docs(frame: pd.DataFrame) -> list[str]:
    docs: list[str] = []
    for v in frame["cast"]:
        actors = split_items(v, max_items=5)
        toks: list[str] = []
        for idx, actor in enumerate(actors):
            slug = to_slug(actor)
            if slug:
                toks.extend([f"act_{slug}"] * (2 if idx < 2 else 1))
        docs.append(" ".join(toks))
    return docs


def build_writer_docs(frame: pd.DataFrame) -> list[str]:
    return [
        " ".join(f"wri_{to_slug(x)}" for x in split_items(v, max_items=2) if to_slug(x))
        for v in frame["writer"]
    ]


def build_context_docs(frame: pd.DataFrame) -> list[str]:
    docs: list[str] = []
    for cnt, lng, yr in zip(frame["country"], frame["language"], frame["year"]):
        toks: list[str] = []
        for c in split_items(cnt, max_items=2):
            slug = to_slug(c)
            if slug:
                toks.append(f"cnt_{slug}")
        if pd.notna(lng) and to_slug(lng):
            toks.append(f"lng_{to_slug(lng)}")
        if pd.notna(yr):
            try:
                decade = int(float(yr) // 10 * 10)
                toks.append(f"dec_{decade}s")
            except (TypeError, ValueError):
                pass
        docs.append(" ".join(toks))
    return docs


def compute_quality_multiplier(df: pd.DataFrame) -> np.ndarray:
    """Vote-confidence logistic curve + asymmetric Bayesian rating shrinkage.

    Examples:
      - 0 votes, no rating           -> ~0.66
      - 52 votes, 6.8 (obscure)      -> ~0.72
      - 163 votes, 3.7 (bad obscure) -> ~0.70
      - 1,415 votes, 6.6 (indie)     -> ~0.89
      - 20,000 votes, 8.1 (foreign)  -> ~1.05
      - 1,000,000+ votes, 8.8        -> ~1.12
    """
    ratings = pd.to_numeric(df["imdb_rating"], errors="coerce").clip(lower=0.0, upper=10.0)
    votes = pd.to_numeric(df["imdb_voting"], errors="coerce").fillna(0.0).clip(lower=0.0)

    v = votes.values.astype(np.float64)
    r = ratings.values.astype(np.float64)
    has_r = ~np.isnan(r)

    prior_c = 5.5
    missing_r = 5.2
    r_safe = np.where(has_r, r, missing_r)

    # Asymmetric shrinkage: high ratings need ~300 votes to earn full credit,
    # while genuinely bad ratings (< 5.5) are not artificially inflated to 5.5.
    m_shrink = np.where(has_r & (r_safe < prior_c), 50.0, 300.0)
    r_adj = np.where(has_r, (v * r_safe + m_shrink * prior_c) / (v + m_shrink), missing_r)

    r_norm = np.clip((r_adj - 3.0) / 6.5, 0.0, 1.0)
    log_v = np.log10(1.0 + v)
    v_conf = 1.0 / (1.0 + np.exp(-1.4 * (log_v - 3.0)))

    qm = 0.58 + 0.34 * v_conf + 0.23 * r_norm
    return qm.astype(np.float32)


def main() -> None:
    started = time.perf_counter()
    if not os.path.exists(INPUT_CSV):
        raise FileNotFoundError(f"active_data.csv not found at {INPUT_CSV}")

    use_cols = {
        "id",
        "title",
        "release_date",
        "year",
        "language",
        "genre",
        "2nd genre",
        "cast",
        "director",
        "writer",
        "country",
        "imdb_rating",
        "imdb_voting",
    }
    df = pd.read_csv(INPUT_CSV, usecols=lambda c: c in use_cols, low_memory=False)
    n = len(df)
    print(f"Loaded active_data.csv: {n:,} rows")

    if "year" not in df.columns:
        df["year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year

    # Verify strict alignment against existing vector_store if present
    v2m_path = os.path.join(VECTOR_DIR, "vector_to_movie_id.npy")
    if os.path.exists(v2m_path):
        v2m = np.load(v2m_path)
        if len(v2m) != n:
            raise ValueError(
                f"Row count mismatch! active_data.csv has {n:,} rows, "
                f"but vector_store/vector_to_movie_id.npy has {len(v2m):,} rows."
            )

    # 1. Build independent L2-normalized TF-IDF blocks
    block_specs = [
        ("genre",    build_genre_docs(df),    1.0, 2, None),
        ("director", build_director_docs(df), 0.9, 2, 60_000),
        ("cast",     build_cast_docs(df),     0.8, 2, 120_000),
        ("writer",   build_writer_docs(df),   0.5, 2, 50_000),
        ("context",  build_context_docs(df),  0.4, 2, None),
    ]

    weighted_blocks: list[csr_matrix] = []
    active_weights: list[float] = []

    for name, docs, weight, min_df, max_feat in block_specs:
        vec = TfidfVectorizer(
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            min_df=min_df,
            max_features=max_feat,
            norm="l2",
            dtype=np.float32,
        )
        mat = vec.fit_transform(docs)
        print(f"  Block {name:8s} | shape={mat.shape} | weight={weight}")
        if mat.shape[1] > 0:
            weighted_blocks.append(mat * np.float32(weight))
            active_weights.append(weight)

    # 2. Horizontal stack + CONSTANT theoretical max-norm scaling (NO row-wise L2 norm!)
    max_norm = float(np.sqrt(sum(w * w for w in active_weights)))
    metadata_matrix: csr_matrix = hstack(weighted_blocks, format="csr", dtype=np.float32)
    metadata_matrix.data /= np.float32(max_norm)

    # 3. Compute redesigned quality_multiplier
    quality_multiplier = compute_quality_multiplier(df)

    # Sanity stats
    q_pct = np.percentile(quality_multiplier, [0, 10, 50, 90, 99, 100])
    print(
        "Quality multiplier percentiles (0/10/50/90/99/100): "
        + " / ".join(f"{x:.3f}" for x in q_pct)
    )

    # 4. Save to vector_store/ (and recommender_artifacts/ if present)
    targets = [VECTOR_DIR]
    if os.path.isdir(ARTIFACTS_DIR):
        targets.append(ARTIFACTS_DIR)

    for target in targets:
        os.makedirs(target, exist_ok=True)
        meta_out = os.path.join(target, "metadata_tfidf.npz")
        qm_out = os.path.join(target, "quality_multiplier.npy")
        save_npz(meta_out, metadata_matrix)
        np.save(qm_out, quality_multiplier)
        print(f"Wrote updated metadata_tfidf.npz & quality_multiplier.npy -> {target}")

    elapsed = time.perf_counter() - started
    meta_mb = os.path.getsize(os.path.join(VECTOR_DIR, "metadata_tfidf.npz")) / (1024 ** 2)
    print(
        f"\nDone in {elapsed:.1f}s | metadata shape={metadata_matrix.shape} "
        f"({meta_mb:.1f} MB) | max_norm={max_norm:.4f}"
    )


if __name__ == "__main__":
    main()