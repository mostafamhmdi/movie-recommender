import sqlite3
import sys
import time
from collections import Counter

import numpy as np

from recommender import DEFAULT_ALPHA, RecommenderEngine

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# فیلم‌های مرجع برای تست کیفی (خود کد تشخیص می‌دهد کدام‌یک پلات دارند و کدام ندارند)
BENCHMARK_FILMS = [
    ("Inception", 2010),
    ("Spirited Away", 2001),
    ("A Separation", 2011),
    ("Her", 2013),
    ("The Godfather", 1972),
    ("Schindler's List", 1993),
    ("Get Smart", 2008),
    ("Pulp Fiction", 1994),
    ("No Hard Feelings", 2023),
]

ALPHA = DEFAULT_ALPHA
TOP_K = 10


def primary_director(director_str: str | None) -> str:
    if not director_str:
        return ""
    return director_str.split(",")[0].strip().lower()


def primary_genre(genre_str: str | None) -> str:
    if not genre_str:
        return ""
    return genre_str.split(",")[0].strip().lower()


def is_doc(genre_str: str | None) -> bool:
    return "documentary" in (genre_str or "").lower()


def find_movie(conn: sqlite3.Connection, title: str, year: int) -> sqlite3.Row | None:
    row = conn.execute(
        """
        SELECT id, title, year, genre, director, duration, imdb_rating, imdb_voting, vector_idx
        FROM movies
        WHERE LOWER(title) = LOWER(?) AND year = ?
        ORDER BY COALESCE(imdb_voting, 0) DESC
        LIMIT 1
        """,
        (title, year),
    ).fetchone()
    if row:
        return row
    return conn.execute(
        """
        SELECT id, title, year, genre, director, duration, imdb_rating, imdb_voting, vector_idx
        FROM movies
        WHERE LOWER(title) = LOWER(?)
        ORDER BY COALESCE(imdb_voting, 0) DESC
        LIMIT 1
        """,
        (title,),
    ).fetchone()


def sample_diverse_movies(
    conn: sqlite3.Connection,
    engine: RecommenderEngine,
    want_plot: bool,
    count: int,
    exclude_ids: set[int],
    min_votes: int = 5000,
) -> list[sqlite3.Row]:
    rows = conn.execute(
        """
        SELECT id, title, year, genre, director, duration, imdb_rating, imdb_voting, vector_idx
        FROM movies
        WHERE COALESCE(imdb_voting, 0) >= ?
          AND COALESCE(duration, 90) >= 60
        ORDER BY COALESCE(popularity, 0) DESC, COALESCE(imdb_voting, 0) DESC
        LIMIT 1500
        """,
        (min_votes,),
    ).fetchall()

    selected = []
    genre_counter: Counter[str] = Counter()
    for r in rows:
        if r["id"] in exclude_ids:
            continue
        vidx = engine.index_for_movie_id(r["id"])
        if vidx is None:
            continue
        has_pl = int(engine.v2p[vidx]) != -1
        has_ov = bool(engine.has_overview[vidx])
        if want_plot and not has_pl:
            continue
        if (not want_plot) and (has_pl or not has_ov):
            continue

        g = primary_genre(r["genre"])
        if genre_counter[g] >= 2 and len(selected) < count:
            continue
        genre_counter[g] += 1
        selected.append(r)
        if len(selected) >= count:
            break
    return selected


def compute_group_stats(
    conn: sqlite3.Connection,
    engine: RecommenderEngine,
    want_plot: bool,
    sample_size: int = 50,
) -> dict[str, float]:
    rows = conn.execute(
        """
        SELECT id, genre, director, duration
        FROM movies
        WHERE COALESCE(imdb_voting, 0) >= 3000
          AND COALESCE(duration, 90) >= 60
        ORDER BY COALESCE(popularity, 0) DESC, COALESCE(imdb_voting, 0) DESC
        LIMIT 3000
        """
    ).fetchall()

    picked = []
    for r in rows:
        vidx = engine.index_for_movie_id(r["id"])
        if vidx is None:
            continue
        has_pl = int(engine.v2p[vidx]) != -1
        has_ov = bool(engine.has_overview[vidx])
        if want_plot and has_pl:
            picked.append(r)
        elif (not want_plot) and (not has_pl) and has_ov:
            picked.append(r)
        if len(picked) >= sample_size:
            break

    total_recs = 0
    low_vote_500 = 0
    zero_vote = 0
    same_dir = 0
    short_leak = 0
    doc_leak = 0
    rec_has_plot = 0
    scores, stories, metas, votes_list, latencies = [], [], [], [], []

    for r in picked:
        t0 = time.perf_counter()
        recs = engine.get_similar(r["id"], limit=TOP_K, alpha=ALPHA, use_cache=False)
        latencies.append((time.perf_counter() - t0) * 1000)

        q_dir = primary_director(r["director"])
        q_is_doc = is_doc(r["genre"])

        for item in recs:
            total_recs += 1
            v = item.get("imdb_voting") or 0
            votes_list.append(v)
            if v == 0:
                zero_vote += 1
            if v < 500:
                low_vote_500 += 1
            if q_dir and primary_director(item.get("director")) == q_dir:
                same_dir += 1
            dur = item.get("duration")
            if dur is not None and 0 < dur < 45:
                short_leak += 1
            if (not q_is_doc) and is_doc(item.get("genre")):
                doc_leak += 1

            r_vidx = engine.index_for_movie_id(item["id"])
            if r_vidx is not None and int(engine.v2p[r_vidx]) != -1:
                rec_has_plot += 1

            scores.append(item["score"])
            stories.append(item["story_sim"])
            metas.append(item["meta_sim"])

    denom = max(1, total_recs)
    return {
        "n_queries": len(picked),
        "avg_latency_ms": float(np.mean(latencies)) if latencies else 0.0,
        "avg_score": float(np.mean(scores)) if scores else 0.0,
        "avg_story_sim": float(np.mean(stories)) if stories else 0.0,
        "avg_meta_sim": float(np.mean(metas)) if metas else 0.0,
        "median_rec_votes": float(np.median(votes_list)) if votes_list else 0.0,
        "pct_low_vote_lt500": 100.0 * low_vote_500 / denom,
        "pct_zero_vote": 100.0 * zero_vote / denom,
        "pct_same_director": 100.0 * same_dir / denom,
        "pct_short_leak": 100.0 * short_leak / denom,
        "pct_doc_leak": 100.0 * doc_leak / denom,
        "pct_rec_has_plot": 100.0 * rec_has_plot / denom,
    }


def format_movie_block(engine: RecommenderEngine, row: sqlite3.Row) -> list[str]:
    vidx = engine.index_for_movie_id(row["id"])
    has_pl = vidx is not None and int(engine.v2p[vidx]) != -1
    has_ov = vidx is not None and bool(engine.has_overview[vidx])
    eff_a = engine.effective_alpha(row["id"], ALPHA)

    t0 = time.perf_counter()
    recs = engine.get_similar(row["id"], limit=TOP_K, alpha=ALPHA, use_cache=False)
    ms = (time.perf_counter() - t0) * 1000

    tag = "HAS_PLOT" if has_pl else ("OVERVIEW_ONLY" if has_ov else "NO_TEXT")
    lines = [
        f"\n### {row['title']} ({row['year']}) | [{tag}] | eff_alpha={eff_a:.2f} | "
        f"dur={row['duration']}m | IMDb={row['imdb_rating']} ({row['imdb_voting'] or 0:,}) | "
        f"Dir: {row['director'] or '-'} | {ms:.1f}ms"
    ]
    for rank, item in enumerate(recs, start=1):
        r_vidx = engine.index_for_movie_id(item["id"])
        r_tag = "P" if (r_vidx is not None and int(engine.v2p[r_vidx]) != -1) else "O"
        votes = item.get("imdb_voting") or 0
        rating = item.get("imdb_rating")
        rating_s = f"{rating:.1f}" if rating is not None else "-"
        dur_s = f"{item['duration']}m" if item.get("duration") else "-m"
        dir_short = (item.get("director") or "-").split(",")[0].strip()
        lines.append(
            f"  {rank:2d}. [{r_tag}] {item['title']} ({item['year']}) | "
            f"sc={item['score']:.3f} (st={item['story_sim']:.3f}, mt={item['meta_sim']:.3f}) | "
            f"★{rating_s} ({votes:,}v) | {dur_s} | {dir_short}"
        )
    return lines


def main() -> None:
    engine = RecommenderEngine()
    if not engine.load():
        raise SystemExit(f"Failed to load recommender: {engine.error}")

    conn = sqlite3.connect(engine.db_path)
    conn.row_factory = sqlite3.Row

    out: list[str] = []
    st = engine.status()
    out.append("=== RECOMMENDER DIAGNOSTIC REPORT ===")
    out.append(
        f"vectors={st['vectors']:,} | dim={st['dim']} | valid_ov={st['overview_valid_count']:,} | "
        f"plots={st['plot_count']:,} | alpha={ALPHA} | non_plot_scale={st.get('non_plot_alpha_scale')}"
    )

    # ۱. آمار کلان روی ۵۰ فیلم پلات‌دار و ۵۰ فیلم بدون پلات
    out.append("\n=== AGGREGATE STATS (50 Popular Feature Films per Group, Top-10 Live) ===")
    for label, want_plot in [("WITH_PLOT", True), ("NO_PLOT (Overview-Only)", False)]:
        gs = compute_group_stats(conn, engine, want_plot=want_plot, sample_size=50)
        out.append(
            f"[{label}] queries={gs['n_queries']} | latency={gs['avg_latency_ms']:.1f}ms | "
            f"score={gs['avg_score']:.3f} (story={gs['avg_story_sim']:.3f}, meta={gs['avg_meta_sim']:.3f})\n"
            f"   median_votes={gs['median_rec_votes']:,.0f} | <500v_noise={gs['pct_low_vote_lt500']:.1f}% | "
            f"0v={gs['pct_zero_vote']:.1f}% | same_dir={gs['pct_same_director']:.1f}% | "
            f"short_leak={gs['pct_short_leak']:.1f}% | doc_leak={gs['pct_doc_leak']:.1f}% | "
            f"rec_has_plot={gs['pct_rec_has_plot']:.1f}%"
        )

    # ۲. تفکیک فیلم‌های بنچمارک + تکمیل خودکار هر دو گروه
    plot_rows: list[sqlite3.Row] = []
    no_plot_rows: list[sqlite3.Row] = []
    seen_ids: set[int] = set()

    for title, year in BENCHMARK_FILMS:
        r = find_movie(conn, title, year)
        if not r:
            continue
        seen_ids.add(r["id"])
        vidx = engine.index_for_movie_id(r["id"])
        if vidx is not None and int(engine.v2p[vidx]) != -1:
            plot_rows.append(r)
        else:
            no_plot_rows.append(r)

    # اگر فیلم‌های بدون پلات کمتر از ۶ تا بودند، خودکار از فیلم‌های معروف بدون پلات پر کن
    need_no_plot = max(0, 6 - len(no_plot_rows))
    if need_no_plot:
        no_plot_rows.extend(
            sample_diverse_movies(conn, engine, want_plot=False, count=need_no_plot, exclude_ids=seen_ids)
        )

    out.append("\n=== GROUP A: BENCHMARK MOVIES WITH WIKIPEDIA PLOT ===")
    for r in plot_rows:
        out.extend(format_movie_block(engine, r))

    out.append("\n=== GROUP B: POPULAR MOVIES WITHOUT PLOT (OVERVIEW ONLY) ===")
    for r in no_plot_rows:
        out.extend(format_movie_block(engine, r))

    conn.close()

    report_text = "\n".join(out)
    with open("eval_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)
    print("\nSaved full report to eval_report.txt")


if __name__ == "__main__":
    main()