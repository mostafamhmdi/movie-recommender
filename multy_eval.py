"""Diagnostic evaluation script for multi-movie recommendations (Blend & Mix).

Runs diverse 2-to-5 film test cases directly against `RecommenderEngine.get_similar_multi`,
prints per-seed score breakdowns and seed-balance stats, and saves the full report
to `eval_multi_report.txt`.
"""

from __future__ import annotations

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

ALPHA = DEFAULT_ALPHA
TOP_K = 10
OUTPUT_PATH = "eval_multi_report.txt"

# سناریوهای تست: (نام سناریو، لیست (عنوان، سال)، حالت‌های مورد تست)
SCENARIOS: list[tuple[str, list[tuple[str, int]], list[str]]] = [
    (
        "1. Cross-Tone Sci-Fi Bridge (Mind-Bending + Emotional AI)",
        [("Inception", 2010), ("Her", 2013)],
        ["blend", "mix"],
    ),
    (
        "2. Dark Crime Thriller Intersection",
        [("The Dark Knight", 2008), ("Se7en", 1995)],
        ["blend", "mix"],
    ),
    (
        "3. Plotless [O] + Plot-Rich [P] Fairness Check",
        [("Pulp Fiction", 1994), ("The Godfather", 1972)],
        ["blend", "mix"],
    ),
    (
        "4. Same-Franchise Test (Harry Potter Duo)",
        [
            ("Harry Potter and the Deathly Hallows: Part 2", 2011),
            ("Harry Potter and the Goblet of Fire", 2005),
        ],
        ["blend", "mix"],
    ),
    (
        "5. Same-Director Decay Check (Nolan Duo)",
        [("Inception", 2010), ("The Prestige", 2006)],
        ["blend", "mix"],
    ),
    (
        "6. Three Completely Different Worlds (3 Seeds)",
        [("The Godfather", 1972), ("Spirited Away", 2001), ("A Separation", 2011)],
        ["blend", "mix"],
    ),
    (
        "7. Full 5-Film Taste Profile (Max Seeds)",
        [
            ("Inception", 2010),
            ("Spirited Away", 2001),
            ("A Separation", 2011),
            ("The Godfather", 1972),
            ("Her", 2013),
        ],
        ["blend", "mix"],
    ),
]


def primary_director(director_str: str | None) -> str:
    if not director_str:
        return ""
    return director_str.split(",")[0].strip().lower()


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
    row = conn.execute(
        """
        SELECT id, title, year, genre, director, duration, imdb_rating, imdb_voting, vector_idx
        FROM movies
        WHERE LOWER(title) = LOWER(?)
        ORDER BY COALESCE(imdb_voting, 0) DESC
        LIMIT 1
        """,
        (title,),
    ).fetchone()
    if row:
        return row
    return conn.execute(
        """
        SELECT id, title, year, genre, director, duration, imdb_rating, imdb_voting, vector_idx
        FROM movies
        WHERE LOWER(title) LIKE LOWER(?)
        ORDER BY COALESCE(imdb_voting, 0) DESC
        LIMIT 1
        """,
        (f"%{title}%",),
    ).fetchone()


def plot_tag(engine: RecommenderEngine, movie_id: int) -> str:
    vidx = engine.index_for_movie_id(movie_id)
    if vidx is None or engine.v2p is None:
        return "?"
    return "P" if int(engine.v2p[vidx]) != -1 else "O"


def short_title(title: str, max_len: int = 18) -> str:
    t = title.strip()
    return t if len(t) <= max_len else t[: max_len - 1].rstrip() + "…"


def format_breakdown(item: dict, seed_title_map: dict[int, str]) -> str:
    bd = item.get("breakdown") or []
    if not bd:
        return "-"
    parts = []
    for entry in bd:
        sid = entry.get("movie_id") or entry.get("id")
        label = short_title(entry.get("title") or seed_title_map.get(sid, f"#{sid}"))
        sc = entry.get("score")
        sc_s = f"{float(sc) * 100:.0f}%" if sc is not None else "-"
        parts.append(f"{label}:{sc_s}")
    return " | ".join(parts)


def dominant_seed_id(item: dict) -> int | None:
    if item.get("primary_seed_id") is not None:
        return int(item["primary_seed_id"])
    bd = item.get("breakdown") or []
    if not bd:
        return None
    best = max(bd, key=lambda x: float(x.get("score") or 0.0))
    sid = best.get("movie_id") or best.get("id")
    return int(sid) if sid is not None else None


def main() -> None:
    engine = RecommenderEngine()
    if not engine.load():
        raise SystemExit(f"Failed to load recommender: {engine.error}")

    if not hasattr(engine, "get_similar_multi"):
        raise SystemExit("RecommenderEngine.get_similar_multi() not found!")

    conn = sqlite3.connect(engine.db_path)
    conn.row_factory = sqlite3.Row

    out: list[str] = []
    st = engine.status()
    out.append("=== MULTI-MOVIE RECOMMENDER DIAGNOSTIC REPORT ===")
    out.append(
        f"vectors={st['vectors']:,} | dim={st['dim']} | plots={st['plot_count']:,} | "
        f"alpha={ALPHA:.2f} | top_k={TOP_K}"
    )

    mode_stats: dict[str, dict[str, list[float] | int]] = {
        "blend": {
            "latencies": [],
            "total": 0,
            "low_vote": 0,
            "short_leak": 0,
            "seed_leak": 0,
            "same_dir": 0,
            "votes": [],
        },
        "mix": {
            "latencies": [],
            "total": 0,
            "low_vote": 0,
            "short_leak": 0,
            "seed_leak": 0,
            "same_dir": 0,
            "votes": [],
        },
    }

    scenario_blocks: list[str] = []

    for name, queries, modes in SCENARIOS:
        resolved: list[sqlite3.Row] = []
        missing: list[str] = []
        for title, year in queries:
            row = find_movie(conn, title, year)
            if row is None:
                missing.append(f"{title} ({year})")
            else:
                resolved.append(row)

        scenario_blocks.append(f"\n======================================================================")
        scenario_blocks.append(f"SCENARIO: {name}")
        if missing:
            scenario_blocks.append(f"  [WARNING] Not found in DB: {', '.join(missing)}")
        if len(resolved) < 2:
            scenario_blocks.append("  [SKIPPED] Fewer than 2 valid seeds resolved.")
            continue

        seed_ids = [int(r["id"]) for r in resolved]
        seed_set = set(seed_ids)
        seed_dirs = {primary_director(r["director"]) for r in resolved if primary_director(r["director"])}
        seed_title_map = {int(r["id"]): str(r["title"]) for r in resolved}

        seed_desc = "  +  ".join(
            f"[{plot_tag(engine, int(r['id']))}] {r['title']} ({r['year']}) "
            f"[Dir: {(r['director'] or '-').split(',')[0].strip()}]"
            for r in resolved
        )
        scenario_blocks.append(f"SEEDS: {seed_desc}")

        for mode in modes:
            t0 = time.perf_counter()
            res = engine.get_similar_multi(seed_ids, mode=mode, limit=TOP_K, alpha=ALPHA)
            ms = (time.perf_counter() - t0) * 1000.0
            items = res.get("items") or []

            ms_bucket = mode_stats[mode]
            ms_bucket["latencies"].append(ms)  # type: ignore[union-attr]

            dom_counter: Counter[int] = Counter()
            dir_counter: Counter[str] = Counter()

            lines = [f"\n  --- MODE: {mode.upper()} | {ms:.1f}ms | returned={len(items)} ---"]
            for rank, item in enumerate(items, start=1):
                mid = int(item["id"])
                votes = int(item.get("imdb_voting") or 0)
                rating = item.get("imdb_rating")
                rating_s = f"{float(rating):.1f}" if rating is not None else "-"
                dur = item.get("duration")
                dur_s = f"{dur}m" if dur else "-m"
                d_full = (item.get("director") or "-").split(",")[0].strip()
                d_norm = d_full.lower()

                ms_bucket["total"] = int(ms_bucket["total"]) + 1
                ms_bucket["votes"].append(votes)  # type: ignore[union-attr]
                if votes < 500:
                    ms_bucket["low_vote"] = int(ms_bucket["low_vote"]) + 1
                if dur is not None and 0 < int(dur) < 45:
                    ms_bucket["short_leak"] = int(ms_bucket["short_leak"]) + 1
                if mid in seed_set:
                    ms_bucket["seed_leak"] = int(ms_bucket["seed_leak"]) + 1
                if d_norm and d_norm in seed_dirs:
                    ms_bucket["same_dir"] = int(ms_bucket["same_dir"]) + 1
                    dir_counter[d_full] += 1

                dom_id = dominant_seed_id(item)
                if dom_id is not None:
                    dom_counter[dom_id] += 1

                tag = plot_tag(engine, mid)
                bd_str = format_breakdown(item, seed_title_map)
                lines.append(
                    f"  {rank:2d}. [{tag}] {item['title']} ({item.get('year')}) | "
                    f"sc={float(item.get('score') or 0):.3f} "
                    f"(st={float(item.get('story_sim') or 0):.3f}, mt={float(item.get('meta_sim') or 0):.3f}) | "
                    f"★{rating_s} ({votes:,}v) | {dur_s} | {d_full}"
                )
                lines.append(f"       └─ breakdown: {bd_str}")

            # خلاصه تعادل فیلم‌های ورودی در این حالت
            balance_str = ", ".join(
                f"{short_title(seed_title_map[sid], 20)}={dom_counter.get(sid, 0)}"
                for sid in seed_ids
            )
            dir_str = (
                ", ".join(f"{k}:{v}" for k, v in dir_counter.most_common())
                if dir_counter
                else "none"
            )
            lines.append(f"  [Balance primary_seed] {balance_str} | [Same-director hits] {dir_str}")
            scenario_blocks.extend(lines)

    # آمار کلان در بالای گزارش
    out.append("\n=== AGGREGATE SUMMARY ACROSS ALL SCENARIOS ===")
    for mode in ("blend", "mix"):
        b = mode_stats[mode]
        total = max(1, int(b["total"]))
        lats = b["latencies"]
        votes = b["votes"]
        avg_lat = float(np.mean(lats)) if lats else 0.0
        med_votes = float(np.median(votes)) if votes else 0.0
        out.append(
            f"[{mode.upper():5s}] runs={len(lats)} | avg_latency={avg_lat:.1f}ms | "
            f"median_votes={med_votes:,.0f} | <500v_noise={100.0 * int(b['low_vote']) / total:.1f}% | "
            f"seed_leak={100.0 * int(b['seed_leak']) / total:.1f}% | "
            f"short_leak={100.0 * int(b['short_leak']) / total:.1f}% | "
            f"same_seed_dir={100.0 * int(b['same_dir']) / total:.1f}%"
        )

    out.extend(scenario_blocks)
    conn.close()

    report_text = "\n".join(out)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)
    print(f"\nSaved full multi-movie report to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()