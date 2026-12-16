"""Comprehensive diagnostic benchmark for Story Search (FA/EN, Short/Long, Anchors, Constraints).

Runs parallel Persian/English pairs, short vibe queries, long plot memories,
anchor+modifier blends, and negation/filter queries against `StorySearchEngine`.
Also audits expected target films (raw overview/plot cosine similarity & raw
semantic rank) so we can pinpoint whether misses come from Qwen3 Persian encoding,
anchor fusion, PRF, lexical boost, or filtering.

Saves full report to `eval_story_report.txt`.
"""

from __future__ import annotations

import sqlite3
import sys
import time
from typing import Any

import numpy as np

from recommender import RecommenderEngine
from story_search import StorySearchEngine

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

TOP_K = 10
OUTPUT_PATH = "eval_story_report.txt"

# هر تست: (کد، گروه، زبان، پرامپت، لیست فیلم‌های هدف موردانتظار به شکل (عنوان، سال یا None))
TEST_CASES: list[dict[str, Any]] = [
    # --- GROUP 1: Parallel Persian vs English Pairs (Isolates Qwen3 FA->EN gap) ---
    {
        "id": "P1_FA",
        "group": "1_PARALLEL_FA_EN",
        "lang": "FA",
        "prompt": "فیلمی شبیه هری پاتر با تم خدایان یونانی",
        "targets": [
            ("Percy Jackson & the Olympians: The Lightning Thief", 2010),
            ("Percy Jackson: Sea of Monsters", 2013),
            ("Clash of the Titans", 2010),
        ],
    },
    {
        "id": "P1_EN",
        "group": "1_PARALLEL_FA_EN",
        "lang": "EN",
        "prompt": "A movie like Harry Potter with Greek gods and mythology",
        "targets": [
            ("Percy Jackson & the Olympians: The Lightning Thief", 2010),
            ("Percy Jackson: Sea of Monsters", 2013),
            ("Clash of the Titans", 2010),
        ],
    },
    {
        "id": "P2_FA",
        "group": "1_PARALLEL_FA_EN",
        "lang": "FA",
        "prompt": "فیلمی که پسری جوان با زن سن بالا در رابطه است",
        "targets": [
            ("The Graduate", 1967),
            ("Harold and Maude", 1971),
            ("The Reader", 2008),
            ("May December", 2023),
            ("The Mother", 2003),
        ],
    },
    {
        "id": "P2_EN",
        "group": "1_PARALLEL_FA_EN",
        "lang": "EN",
        "prompt": "A young man has a romantic affair with a much older woman",
        "targets": [
            ("The Graduate", 1967),
            ("Harold and Maude", 1971),
            ("The Reader", 2008),
            ("May December", 2023),
            ("The Mother", 2003),
        ],
    },
    {
        "id": "P3_FA",
        "group": "1_PARALLEL_FA_EN",
        "lang": "FA",
        "prompt": "فیلمی که پدر پسرش را به قتل میرساند",
        "targets": [
            ("The Shining", 1980),
            ("The Killing of a Sacred Deer", 2017),
            ("Frailty", 2001),
            ("The Stepfather", 1987),
        ],
    },
    {
        "id": "P3_EN",
        "group": "1_PARALLEL_FA_EN",
        "lang": "EN",
        "prompt": "A father murders his own son",
        "targets": [
            ("The Shining", 1980),
            ("The Killing of a Sacred Deer", 2017),
            ("Frailty", 2001),
            ("The Stepfather", 1987),
        ],
    },
    {
        "id": "P4_FA",
        "group": "1_PARALLEL_FA_EN",
        "lang": "FA",
        "prompt": "مردی که در یک روز تکراری گیر افتاده و هر صبح دوباره همان روز را زندگی می‌کند",
        "targets": [
            ("Groundhog Day", 1993),
            ("Palm Springs", 2020),
            ("Edge of Tomorrow", 2014),
        ],
    },
    {
        "id": "P4_EN",
        "group": "1_PARALLEL_FA_EN",
        "lang": "EN",
        "prompt": "A man trapped in a time loop reliving the exact same day over and over",
        "targets": [
            ("Groundhog Day", 1993),
            ("Palm Springs", 2020),
            ("Edge of Tomorrow", 2014),
        ],
    },
    # --- GROUP 2: Short Vibe / Motif Prompts (FA & EN) ---
    {
        "id": "S1_FA",
        "group": "2_SHORT_VIBE",
        "lang": "FA",
        "prompt": "جنگ در زیردریایی و تنش روانی شدید",
        "targets": [
            ("Das Boot", 1981),
            ("The Hunt for Red October", 1990),
            ("Crimson Tide", 1995),
        ],
    },
    {
        "id": "S2_FA",
        "group": "2_SHORT_VIBE",
        "lang": "FA",
        "prompt": "استاد سخت‌گیر موسیقی که شاگردش را تا مرز جنون می‌برد",
        "targets": [
            ("Whiplash", 2014),
            ("Black Swan", 2010),
            ("Tár", 2022),
        ],
    },
    {
        "id": "S3_EN",
        "group": "2_SHORT_VIBE",
        "lang": "EN",
        "prompt": "Lonely neon-lit Tokyo nights, quiet melancholy and fleeting connection",
        "targets": [
            ("Lost in Translation", 2003),
            ("Fallen Angels", 1995),
            ("Her", 2013),
        ],
    },
    {
        "id": "S4_EN",
        "group": "2_SHORT_VIBE",
        "lang": "EN",
        "prompt": "Chess prodigy obsession and psychological rivalry",
        "targets": [
            ("Searching for Bobby Fischer", 1993),
            ("Pawn Sacrifice", 2014),
            ("Queen of Katwe", 2016),
        ],
    },
    # --- GROUP 3: Long Detailed Plot Memories (FA & EN) ---
    {
        "id": "L1_FA",
        "group": "3_LONG_PLOT",
        "lang": "FA",
        "prompt": (
            "یک خانواده فقیر با نقشه‌ای زیرکانه تک‌تک اعضایشان را به عنوان معلم خصوصی، "
            "راننده و خدمتکار وارد خانه یک خانواده ثروتمند می‌کنند اما در زیرزمین خانه "
            "راز وحشتناکی پنهان شده که همه چیز را به فاجعه می‌کشاند."
        ),
        "targets": [
            ("Parasite", 2019),
            ("Shoplifters", 2018),
            ("The Handmaiden", 2016),
        ],
    },
    {
        "id": "L2_FA",
        "group": "3_LONG_PLOT",
        "lang": "FA",
        "prompt": (
            "مردی که از بدو تولد تمام زندگی‌اش داخل یک شهر مصنوعی و استودیوی تلویزیونی "
            "عظیم بوده و همه آدم‌های اطرافش بازیگرند، کم‌کم به رفتارهای عجیب اطرافیان شک "
            "می‌کند و تصمیم می‌گیرد از مرز دریا عبور کند و حقیقت را بفهمد."
        ),
        "targets": [
            ("The Truman Show", 1998),
            ("Dark City", 1998),
            ("The Matrix", 1999),
        ],
    },
    {
        "id": "L3_EN",
        "group": "3_LONG_PLOT",
        "lang": "EN",
        "prompt": (
            "A banker wrongly convicted of murdering his wife and her lover is sent to a "
            "brutal prison where he befriends a smuggler, uses his financial skills for the "
            "corrupt warden, and spends decades secretly digging a tunnel behind a poster to escape."
        ),
        "targets": [
            ("The Shawshank Redemption", 1994),
            ("Escape from Alcatraz", 1979),
            ("The Green Mile", 1999),
        ],
    },
    {
        "id": "L4_EN",
        "group": "3_LONG_PLOT",
        "lang": "EN",
        "prompt": (
            "A linguist is recruited by the military after twelve mysterious alien spacecraft "
            "land around the globe. As she learns to decipher their circular written language, "
            "her perception of time begins to shift and she experiences memories of a daughter "
            "who has not been born yet."
        ),
        "targets": [
            ("Arrival", 2016),
            ("Contact", 1997),
            ("Interstellar", 2014),
        ],
    },
    # --- GROUP 4: Anchor + Modifier Blends (FA & EN) ---
    {
        "id": "A1_FA",
        "group": "4_ANCHOR_MODIFIER",
        "lang": "FA",
        "prompt": "یه فیلم علمی تخیلی مثل Interstellar بعد از ۲۰۱۰ که ترسناک نباشه و حس تنهایی داشته باشه",
        "targets": [
            ("Arrival", 2016),
            ("The Martian", 2015),
            ("Ad Astra", 2019),
            ("Gravity", 2013),
        ],
    },
    {
        "id": "A2_FA",
        "group": "4_ANCHOR_MODIFIER",
        "lang": "FA",
        "prompt": "شبیه Inception ولی عاشقانه‌تر و درباره پاک کردن خاطرات",
        "targets": [
            ("Eternal Sunshine of the Spotless Mind", 2004),
            ("Vanilla Sky", 2001),
            ("Her", 2013),
        ],
    },
    {
        "id": "A3_EN",
        "group": "4_ANCHOR_MODIFIER",
        "lang": "EN",
        "prompt": "Something like The Godfather but set in modern corporate business or Wall Street",
        "targets": [
            ("Wall Street", 1987),
            ("The Wolf of Wall Street", 2013),
            ("Margin Call", 2011),
            ("American Psycho", 2000),
        ],
    },
    {
        "id": "A4_EN",
        "group": "4_ANCHOR_MODIFIER",
        "lang": "EN",
        "prompt": "Like Spirited Away but darker and about war or survival",
        "targets": [
            ("Grave of the Fireflies", 1988),
            ("Princess Mononoke", 1997),
            ("Nausicaä of the Valley of the Wind", 1984),
        ],
    },
    # --- GROUP 5: Constraints, Negations, Languages & Hidden Gems ---
    {
        "id": "C1_FA",
        "group": "5_CONSTRAINTS_NEGATION",
        "lang": "FA",
        "prompt": "یه فیلم معمایی کره‌ای ناشناخته با پایان غافلگیرکننده",
        "targets": [
            ("Memories of Murder", 2003),
            ("The Wailing", 2016),
            ("Forgotten", 2017),
            ("The Handmaiden", 2016),
            ("Mother", 2009),
        ],
    },
    {
        "id": "C2_FA",
        "group": "5_CONSTRAINTS_NEGATION",
        "lang": "FA",
        "prompt": "فیلم دادگاهی و حقوقی دهه ۹۰ درباره وکیلی که به دنبال حقیقت است، کمدی نباشه",
        "targets": [
            ("A Few Good Men", 1992),
            ("Primal Fear", 1996),
            ("The Firm", 1993),
            ("Philadelphia", 1993),
        ],
    },
    {
        "id": "C3_EN",
        "group": "5_CONSTRAINTS_NEGATION",
        "lang": "EN",
        "prompt": "Underrated French psychological thriller after 2005, not horror, about obsession",
        "targets": [
            ("Tell No One", 2006),
            ("Elle", 2016),
            ("Caché", 2005),
            ("Anatomy of a Fall", 2023),
        ],
    },
    {
        "id": "C4_FA",
        "group": "5_CONSTRAINTS_NEGATION",
        "lang": "FA",
        "prompt": "فیلم ایرانی درام درباره بحران اخلاقی و قضاوت در خانواده",
        "targets": [
            ("A Separation", 2011),
            ("About Elly", 2009),
            ("The Salesman", 2016),
            ("A Hero", 2021),
        ],
    },
]


def find_movie(conn: sqlite3.Connection, title: str, year: int | None) -> sqlite3.Row | None:
    if year is not None:
        row = conn.execute(
            """
            SELECT id, title, year, genre, language, imdb_rating, imdb_voting, duration, vector_idx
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
        SELECT id, title, year, genre, language, imdb_rating, imdb_voting, duration, vector_idx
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
        SELECT id, title, year, genre, language, imdb_rating, imdb_voting, duration, vector_idx
        FROM movies
        WHERE LOWER(title) LIKE LOWER(?)
        ORDER BY COALESCE(imdb_voting, 0) DESC
        LIMIT 1
        """,
        (f"%{title}%",),
    ).fetchone()


def detect_encoder(story_engine: StorySearchEngine):
    """Find the text->vector method on StorySearchEngine for raw semantic auditing."""
    for name in ("encode_query", "_encode_query", "encode", "_encode", "embed_query", "embed"):
        fn = getattr(story_engine, name, None)
        if callable(fn):
            return fn
    return None


def audit_targets_raw(
    engine: RecommenderEngine,
    encode_fn,
    clean_query: str,
    target_rows: list[tuple[str, sqlite3.Row | None]],
    returned_ids: list[int],
) -> list[str]:
    """Check where expected targets landed in Top-K AND in raw Qwen3 vector space."""
    if not target_rows:
        return []

    q_vec = None
    s_ov = None
    s_pl_full = None
    s_max = None
    s_max_qm = None

    if encode_fn is not None and clean_query.strip():
        try:
            vec = encode_fn(clean_query.strip())
            if vec is not None:
                q_vec = np.asarray(vec, dtype=np.float32).ravel()
                if q_vec.shape[0] == engine.dim:
                    assert engine.overview is not None and engine.has_overview is not None
                    assert engine.plot is not None and engine.plot_vector_idx is not None
                    assert engine.qm is not None and engine.v2m is not None
                    s_ov = np.maximum(0.0, engine.overview @ q_vec)
                    s_ov[~engine.has_overview] = 0.0
                    s_pl_compact = np.maximum(0.0, engine.plot @ q_vec)
                    s_pl_full = np.zeros_like(s_ov)
                    s_pl_full[engine.plot_vector_idx] = s_pl_compact
                    s_max = np.maximum(s_ov, s_pl_full)
                    invalid = engine.v2m == -1
                    s_max[invalid] = -1.0
                    s_max_qm = s_max * engine.qm
                    s_max_qm[invalid] = -1.0
        except Exception:
            q_vec = None

    lines: list[str] = ["  [Target Audit]"]
    for label, row in target_rows:
        if row is None:
            lines.append(f"    - {label}: NOT FOUND IN DB")
            continue
        mid = int(row["id"])
        final_rank = f"HIT #{returned_ids.index(mid) + 1}" if mid in returned_ids else "MISS"
        vidx = engine.index_for_movie_id(mid)
        if vidx is None or s_ov is None or s_pl_full is None or s_max is None or s_max_qm is None:
            lines.append(f"    - {row['title']} ({row['year']}) -> {final_rank}")
            continue

        ov_val = float(s_ov[vidx])
        has_pl = engine.v2p is not None and int(engine.v2p[vidx]) != -1
        pl_val = float(s_pl_full[vidx]) if has_pl else None
        raw_rank = int(np.sum(s_max > s_max[vidx])) + 1
        qm_rank = int(np.sum(s_max_qm > s_max_qm[vidx])) + 1
        qm_val = float(engine.qm[vidx]) if engine.qm is not None else 1.0
        pl_str = f"{pl_val:.3f}" if pl_val is not None else "no_plot"
        lines.append(
            f"    - {row['title']} ({row['year']}) [{row['imdb_voting'] or 0:,}v, qm={qm_val:.2f}] -> "
            f"{final_rank} | raw_ov={ov_val:.3f}, raw_pl={pl_str} | "
            f"raw_sem_rank=#{raw_rank:,}, qm_sem_rank=#{qm_rank:,}"
        )
    return lines


def plot_tag(engine: RecommenderEngine, movie_id: int) -> str:
    vidx = engine.index_for_movie_id(movie_id)
    if vidx is None or engine.v2p is None:
        return "?"
    return "P" if int(engine.v2p[vidx]) != -1 else "O"


def main() -> None:
    print("Loading RecommenderEngine...")
    engine = RecommenderEngine()
    if not engine.load():
        raise SystemExit(f"Failed to load recommender: {engine.error}")

    story_engine = StorySearchEngine(engine)
    encode_fn = detect_encoder(story_engine)

    # Warm up local Qwen3 model once so model load time doesn't skew test #1 latency
    print("Warming up local Qwen3-Embedding-0.6B model...")
    t_warm = time.perf_counter()
    try:
        _ = story_engine.search("A detective investigates a mystery", limit=3)
    except Exception as exc:
        raise SystemExit(f"StorySearchEngine warm-up failed: {exc}") from exc
    warm_ms = (time.perf_counter() - t_warm) * 1000.0
    print(f"Warm-up done in {warm_ms:.0f} ms. Running {len(TEST_CASES)} test cases...\n")

    conn = sqlite3.connect(engine.db_path)
    conn.row_factory = sqlite3.Row

    out: list[str] = []
    out.append("=== STORY SEARCH COMPREHENSIVE DIAGNOSTIC REPORT ===")
    out.append(
        f"cases={len(TEST_CASES)} | top_k={TOP_K} | model_warmup_ms={warm_ms:.0f} | "
        f"encoder_detected={encode_fn.__name__ if encode_fn else 'None'}"
    )
    out.append(f"story_status={story_engine.status()}")

    summary_buckets: dict[str, dict[str, Any]] = {}
    lang_buckets: dict[str, dict[str, Any]] = {
        "FA": {"n": 0, "hit_any": 0, "lat": [], "enc": [], "ret": [], "low_v": 0, "tot_r": 0},
        "EN": {"n": 0, "hit_any": 0, "lat": [], "enc": [], "ret": [], "low_v": 0, "tot_r": 0},
    }

    case_blocks: list[str] = []

    for idx_case, tc in enumerate(TEST_CASES, start=1):
        cid = tc["id"]
        grp = tc["group"]
        lang = tc["lang"]
        prompt = tc["prompt"]
        print(f"  [{idx_case:2d}/{len(TEST_CASES)}] {cid} ({lang})...", flush=True)

        t0 = time.perf_counter()
        res = story_engine.search(prompt, limit=TOP_K)
        wall_ms = (time.perf_counter() - t0) * 1000.0

        parsed = res.get("parsed") or {}
        clean_q = str(parsed.get("clean_story_query") or "")
        chips = parsed.get("chips") or []
        timing = res.get("timing_ms") or {}
        items = res.get("items") or []
        returned_ids = [int(it["id"]) for it in items]

        # Resolve expected targets
        target_rows: list[tuple[str, sqlite3.Row | None]] = [
            (f"{t} ({y})" if y else t, find_movie(conn, t, y))
            for t, y in tc.get("targets", [])
        ]
        target_ids = {int(r["id"]) for _, r in target_rows if r is not None}
        hit_any = bool(target_ids.intersection(returned_ids))

        # Update group & lang metrics
        b = summary_buckets.setdefault(
            grp, {"n": 0, "hit_any": 0, "lat": [], "low_v": 0, "tot_r": 0, "short": 0}
        )
        b["n"] += 1
        b["hit_any"] += int(hit_any)
        b["lat"].append(wall_ms)

        lb = lang_buckets[lang]
        lb["n"] += 1
        lb["hit_any"] += int(hit_any)
        lb["lat"].append(wall_ms)
        if timing.get("encode") is not None:
            lb["enc"].append(float(timing["encode"]))
        if timing.get("retrieve") is not None:
            lb["ret"].append(float(timing["retrieve"]))

        chips_str = (
            " | ".join(f"[{c.get('type')}:{c.get('label')}]" for c in chips)
            if chips
            else "(no chips)"
        )
        t_str = (
            f"wall={wall_ms:.0f}ms "
            f"(parse={timing.get('parse', '-')}, enc={timing.get('encode', '-')}, "
            f"ret={timing.get('retrieve', '-')})"
        )

        case_blocks.append("\n======================================================================")
        case_blocks.append(f"[{cid}] ({grp} | {lang}) | {t_str} | target_hit={'YES' if hit_any else 'NO'}")
        case_blocks.append(f"PROMPT : {prompt}")
        case_blocks.append(f"CLEAN_Q: {clean_q!r}")
        case_blocks.append(f"CHIPS  : {chips_str}")

        for rank, it in enumerate(items, start=1):
            mid = int(it["id"])
            votes = int(it.get("imdb_voting") or 0)
            rating = it.get("imdb_rating")
            r_s = f"{float(rating):.1f}" if rating is not None else "-"
            dur = it.get("duration")
            dur_s = f"{dur}m" if dur else "-m"
            tag = plot_tag(engine, mid)
            reasons = ", ".join(it.get("match_reasons") or [])
            mark = " <<< TARGET" if mid in target_ids else ""

            b["tot_r"] += 1
            lb["tot_r"] += 1
            if votes < 500:
                b["low_v"] += 1
                lb["low_v"] += 1
            if dur is not None and 0 < int(dur) < 45:
                b["short"] += 1

            sc = float(it.get("score") or 0.0)
            st = it.get("story_sim")
            st_s = f"{float(st):.3f}" if st is not None else "-"
            anc = it.get("anchor_sim")
            anc_s = f", anc={float(anc):.3f}" if anc is not None else ""
            lex_s = " [LEX]" if it.get("lexical_hit") else ""

            case_blocks.append(
                f"  {rank:2d}. [{tag}] {it['title']} ({it.get('year')}) | "
                f"sc={sc:.3f} (st={st_s}{anc_s}){lex_s} | ★{r_s} ({votes:,}v) | "
                f"{dur_s} | {reasons}{mark}"
            )

        # Raw Qwen3 audit on expected targets (using clean_q if present, else full prompt)
        audit_text = clean_q if clean_q.strip() else prompt
        case_blocks.extend(audit_targets_raw(engine, encode_fn, audit_text, target_rows, returned_ids))

    # Build executive summary tables at top of report
    out.append("\n=== SUMMARY BY LANGUAGE (FA vs EN) ===")
    for lang in ("FA", "EN"):
        lb = lang_buckets[lang]
        n = max(1, lb["n"])
        tot_r = max(1, lb["tot_r"])
        enc_avg = f"{np.mean(lb['enc']):.0f}ms" if lb["enc"] else "-"
        ret_avg = f"{np.mean(lb['ret']):.0f}ms" if lb["ret"] else "-"
        out.append(
            f"[{lang}] cases={lb['n']} | target_hit_rate={100.0 * lb['hit_any'] / n:5.1f}% "
            f"({lb['hit_any']}/{lb['n']}) | avg_wall={np.mean(lb['lat']):.0f}ms "
            f"(enc={enc_avg}, ret={ret_avg}) | <500v_noise={100.0 * lb['low_v'] / tot_r:.1f}%"
        )

    out.append("\n=== SUMMARY BY CATEGORY ===")
    for grp, b in sorted(summary_buckets.items()):
        n = max(1, b["n"])
        tot_r = max(1, b["tot_r"])
        out.append(
            f"[{grp:22s}] cases={b['n']} | hit_rate={100.0 * b['hit_any'] / n:5.1f}% "
            f"({b['hit_any']}/{b['n']}) | avg_ms={np.mean(b['lat']):.0f}ms | "
            f"<500v={100.0 * b['low_v'] / tot_r:.1f}% | short_leak={100.0 * b['short'] / tot_r:.1f}%"
        )

    out.extend(case_blocks)
    conn.close()

    report_text = "\n".join(out)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"\nDone! Saved full diagnostic report to {OUTPUT_PATH}")
    print("\n".join(out[: 5 + len(summary_buckets) + 4]))


if __name__ == "__main__":
    main()