import sys
import time

import numpy as np
import sqlite3

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from fastapi.testclient import TestClient  # noqa: E402

from app import app, story_engine  # noqa: E402
from recommender import CACHE_POOL, engine  # noqa: E402


def timed(label, fn):
    t = time.perf_counter()
    out = fn()
    ms = (time.perf_counter() - t) * 1000
    print(f"    {label}: {ms:.1f} ms")
    return out, ms


PASS = 0
FAIL = 0


def check(name, condition, detail=""):
    global PASS, FAIL
    if condition:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {detail}")


def movie_row(movie_id, conn):
    row = conn.execute(
        "SELECT id, title, year, duration, vector_idx FROM movies WHERE id = ?",
        (movie_id,),
    ).fetchone()
    return row


with TestClient(app) as client:
    conn = sqlite3.connect("movies.db")
    conn.row_factory = sqlite3.Row

    print("\n=== 1. Health & dual vector store status ===")
    health = client.get("/api/health").json()
    print("   ", health)
    rec = health["recommender"]
    check("health ok", health.get("ok") is True)
    check("recommender ready", rec["ready"] is True, str(rec))
    check("vectors match total movies", rec["vectors"] == health["total_movies"])
    check("embedding_dim present", rec["embedding_dim"] == rec["dim"] and rec["dim"] > 0, str(rec["dim"]))
    check("overview count reported", isinstance(rec["overview_valid_count"], int) and rec["overview_valid_count"] > 0, str(rec["overview_valid_count"]))
    check("plot count reported", isinstance(rec["plot_count"], int) and rec["plot_count"] > 0, str(rec["plot_count"]))
    check("no legacy reliability flag", "story_reliable_vectors" not in rec)
    story_status = health.get("story_search", {})
    check(
        "story model detected without loading weights",
        story_status.get("model_found") is True and story_status.get("model_loaded") is False,
        str(story_status),
    )

    print("\n=== 2. Existing endpoints still work ===")
    r = client.get("/api/movies/random?limit=6")
    check("random returns 6", r.status_code == 200 and len(r.json()["items"]) == 6)

    r = client.get("/api/genres?limit=10")
    check("genres returns 10", r.status_code == 200 and len(r.json()["genres"]) == 10)

    r = client.get("/api/languages?limit=5")
    check("languages returns 5", r.status_code == 200 and len(r.json()["languages"]) == 5)

    r = client.get("/api/movies?q=Godfather&limit=5")
    check("search q=Godfather", r.status_code == 200 and r.json()["total"] > 0)

    r = client.get("/api/movies?genre=Drama&year_min=2000&rating_min=8.0&sort=rating&limit=5")
    check("filtered browse", r.status_code == 200 and r.json()["total"] > 0)

    r = client.get("/api/movies?sort=hidden&rating_min=7.0&min_votes=500&max_votes=50000&limit=5")
    check(
        "hidden-gems sort + max_votes filter",
        r.status_code == 200 and 0 < r.json()["total"] and len(r.json()["items"]) > 0,
    )

    print("\n=== 2b. New curation / autocomplete / genre helpers ===")
    sug = client.get("/api/search/suggest?q=Godfather&limit=8").json()
    check(
        "suggest 'Godfather' ranks The Godfather #1",
        sug["items"] and sug["items"][0]["title"] == "The Godfather",
        str(sug["items"][0]["title"] if sug["items"] else None),
    )
    sug = client.get("/api/search/suggest?q=Inception&limit=8").json()
    check(
        "suggest 'Inception' ranks Inception #1",
        sug["items"] and sug["items"][0]["title"] == "Inception",
        str(sug["items"][0]["title"] if sug["items"] else None),
    )
    check(
        "suggest rows carry director + genre + poster fields",
        all(
            key in sug["items"][0]
            for key in ("id", "title", "year", "poster_path", "imdb_rating", "director", "genre")
        ),
    )

    spotlight = client.get("/api/movies/spotlight").json()
    check(
        "spotlight returns acclaimed film with overview/poster",
        spotlight.get("imdb_rating", 0) >= 7.4
        and spotlight.get("imdb_voting", 0) >= 25000
        and bool(spotlight.get("poster_path"))
        and bool(spotlight.get("overview")),
        str({k: spotlight.get(k) for k in ("title", "imdb_rating", "imdb_voting")}),
    )

    r = client.get("/api/movies/random?acclaimed=true&require_poster=true&limit=8")
    check(
        "random acclaimed returns 8 high-quality posters",
        r.status_code == 200
        and len(r.json()["items"]) == 8
        and all(i["imdb_rating"] >= 7.4 and i["poster_path"] for i in r.json()["items"]),
    )

    canon = client.get("/api/genres?canonical=true&limit=40").json()["genres"]
    names = [g["name"] for g in canon]
    check("canonical genres present", "Drama" in names and "Science Fiction" in names)
    check(
        "canonical genres exclude noisy artefacts",
        not any(n.lower() in ("drama film", "comedy film") or n.lower().endswith(" film") for n in names),
        str(names[:8]),
    )
    showcase = client.get("/api/genres/showcase").json()["genres"]
    drama = next((g for g in showcase if g["name"] == "Drama"), None)
    check(
        "genre showcase exposes counts + 3 poster paths",
        drama is not None and drama["count"] > 0 and len(drama["posters"]) == 3,
        str(drama and {k: drama[k] for k in ("name", "count")}),
    )

    print("\n=== 3. Detail page similar items are hybrid recommendations ===")
    # Metropolis (id=2) has an overview but no plot -> must stay ungated now.
    detail, detail_ms = timed("GET /api/movies/2", lambda: client.get("/api/movies/2"))
    check("detail status 200", detail.status_code == 200)
    payload = detail.json()
    similar = payload["similar"]
    check("detail has similar items", len(similar) > 0, str(len(similar)))
    required = {"score", "story_sim", "meta_sim", "id", "title", "year", "genre", "director", "poster_path", "imdb_rating", "imdb_voting"}
    check("similar items carry score fields", required.issubset(set(similar[0].keys())), str(sorted(similar[0].keys())))
    check(
        "similar scores sorted desc",
        all(similar[i]["score"] >= similar[i + 1]["score"] for i in range(len(similar) - 1)),
    )
    check("no self reference", all(item["id"] != 2 for item in similar))
    print("    Sample hybrid recommendations:")
    for item in similar[:5]:
        print(
            f"      {item['title']} ({item['year']}) "
            f"score={item['score']:.3f} story={item['story_sim']:.3f} meta={item['meta_sim']:.3f}"
        )

    print("\n=== 4. Dedicated /similar endpoint (limit + alpha) ===")
    res, sim_ms = timed(
        "GET /api/movies/2/similar?limit=10&alpha=0.7",
        lambda: client.get("/api/movies/2/similar?limit=10&alpha=0.7"),
    )
    check("similar status 200", res.status_code == 200)
    data = res.json()
    check("returns 10 items", len(data["items"]) == 10, str(len(data["items"])))
    check("alpha echoed", abs(data["alpha"] - 0.7) < 1e-9, str(data["alpha"]))
    check("movie summary present", data["movie"]["title"] == "Metropolis")
    check(
        "sorted descending by score",
        all(data["items"][i]["score"] >= data["items"][i + 1]["score"] for i in range(len(data["items"]) - 1)),
    )
    check("all have story/meta sims", all("story_sim" in i and "meta_sim" in i for i in data["items"]))
    check("all have cast + overview", all("cast" in i and "overview" in i for i in data["items"]))

    print("\n=== 5. No legacy 0.45 gating on overview-only films ===")
    # Metropolis has overview but no plot -> effective_alpha must equal requested alpha.
    thin = client.get("/api/movies/2/similar?limit=3&alpha=1.0").json()
    check(
        "overview-only film keeps effective_alpha == alpha (no 0.45 gate)",
        abs(thin["effective_alpha"] - 1.0) < 1e-9,
        str(thin["effective_alpha"]),
    )
    check(
        "overview-only film returns relevant neighbours",
        len(thin["items"]) == 3 and thin["items"][0]["story_sim"] > 0.2,
        str(thin["items"][0]["story_sim"] if thin["items"] else None),
    )
    # Pulp Fiction (id=57) is plotless but has a valid overview -> no gating, and its
    # overview neighbours should share crime/thriller subject matter.
    pf = client.get("/api/movies/57/similar?limit=10&alpha=1.0").json()
    check(
        "Pulp Fiction keeps effective_alpha == alpha",
        abs(pf["effective_alpha"] - 1.0) < 1e-9,
        str(pf["effective_alpha"]),
    )
    crime_genres = ("crime", "thriller", "drama", "action", "mystery", "film-noir")
    relevant = sum(
        1
        for i in pf["items"]
        if any(g in (i.get("genre") or "").lower() for g in crime_genres)
    )
    check(
        "Pulp Fiction neighbours are crime/thriller adjacent",
        relevant >= 8,
        f"{relevant}/10 relevant: {[i['genre'] for i in pf['items'][:3]]}",
    )

    # Plot-rich film keeps alpha too.
    rich = client.get("/api/movies/321526/similar?limit=3&alpha=1.0").json()
    check(
        "plot-rich film keeps effective_alpha == alpha",
        abs(rich["effective_alpha"] - 1.0) < 1e-9,
        str(rich["effective_alpha"]),
    )

    print("\n=== 6. Feature-film duration guard (no short films) ===")
    for title, mid in [("Inception", 337876), ("Spirited Away", 323749), ("The Matrix", 321526)]:
        q = movie_row(mid, conn)
        assert q is not None, title
        recs = client.get(f"/api/movies/{mid}/similar?limit=20&alpha=0.60").json()["items"]
        durations = [i.get("duration") for i in recs]
        shorts = [d for d in durations if d is not None and 0 < d < 45]
        check(f"{title} (dur={q['duration']}) has no sub-45min recs", not shorts, f"shorts={shorts}")

    # A short-film query should still be allowed to match other short films.
    short_q = conn.execute(
        "SELECT id, title, duration FROM movies WHERE duration BETWEEN 5 AND 40 AND vector_idx >= 0 ORDER BY imdb_voting DESC LIMIT 1"
    ).fetchone()
    if short_q:
        srecs = client.get(f"/api/movies/{short_q['id']}/similar?limit=12&alpha=0.60").json()["items"]
        check(
            f"short query '{short_q['title']}' not force-filtered",
            len(srecs) > 0,
            str(len(srecs)),
        )

    print("\n=== 7. Custom alpha must not overwrite the 0.60 cache ===")
    cached_06 = client.get("/api/movies/2").json()["similar"]
    check(
        "alpha=0.7 does not overwrite default cache",
        [i["id"] for i in cached_06][:3] != [i["id"] for i in data["items"]][:3],
    )

    print("\n=== 8. Read-through cache behaviour ===")
    client.get("/api/movies/2")
    _, hit_ms = timed("cache hit (alpha=0.60)", lambda: client.get("/api/movies/2/similar?limit=12&alpha=0.60"))
    check("cache hit is fast", hit_ms < 60, f"{hit_ms:.1f} ms")

    cached_rows = conn.execute(
        "SELECT COUNT(*) FROM movie_recommendations WHERE movie_id = 2"
    ).fetchone()[0]
    check("cache table populated for movie 2", cached_rows == 20, str(cached_rows))

    print("\n=== 9. Batched precompute parity with get_similar() ===")
    probe_ids = [337876, 323749, 2, 57, 321526]
    probe_idx = np.array([engine.index_for_movie_id(m) for m in probe_ids], dtype=np.int64)
    batch_scores, batch_story, batch_meta, batch_ea = engine.score_batch(probe_idx, 0.60)
    for row, mid in enumerate(probe_ids):
        live = engine.get_similar(mid, limit=10, alpha=0.60, use_cache=False)
        # Mirror get_similar(): it ranks a wide pool via select_top_k, which
        # applies soft same-director decay. Raw argpartition would diverge here.
        pool = max(10, CACHE_POOL)
        top, top_scores = engine.select_top_k(batch_scores[row], probe_idx[row], pool)
        top_batch = [
            (int(engine.v2m[col]), float(sc))
            for col, sc in zip(top, top_scores)
            if float(sc) >= 0.0 and int(engine.v2m[col]) > 0
        ][: len(live)]
        check(
            f"batch top-10 matches live (movie {mid})",
            [rid for rid, _ in top_batch] == [i["id"] for i in live],
            f"batch={[r for r,_ in top_batch][:5]} live={[i['id'] for i in live][:5]}",
        )
        if top_batch and live:
            check(
                f"batch scores match live (movie {mid})",
                abs(top_batch[0][1] - live[0]["score"]) < 1e-5,
                f"{top_batch[0][1]} vs {live[0]['score']}",
            )

    print("\n=== 9b. Multi-movie blend / mix endpoint ===")
    multi_seed_ids = [337876, 323749]
    blend_res, _ = timed(
        "multi blend (2 movies, live)",
        lambda: client.get(
            f"/api/recommend/multi?ids={multi_seed_ids[0]},{multi_seed_ids[1]}&mode=blend&limit=12&alpha=0.60"
        ),
    )
    check("multi blend status 200", blend_res.status_code == 200, str(blend_res.status_code))
    blend_payload = blend_res.json()
    blend_items = blend_payload.get("items", [])
    check(
        "blend seeds ordered",
        [s["id"] for s in blend_payload.get("seeds", [])] == multi_seed_ids,
        str([s.get("id") for s in blend_payload.get("seeds", [])]),
    )
    check("blend mode echoed", blend_payload.get("mode") == "blend")
    check("blend items present", len(blend_items) > 0, str(len(blend_items)))
    check(
        "blend excludes all seed ids",
        all(item["id"] not in multi_seed_ids for item in blend_items),
        str([item.get("id") for item in blend_items[:5]]),
    )
    check(
        "blend breakdown matches seed order",
        all(
            [b["movie_id"] for b in item.get("breakdown", [])] == multi_seed_ids
            for item in blend_items
        ),
        str(blend_items[0].get("breakdown") if blend_items else None),
    )
    check(
        "blend items carry primary_seed_id",
        all(item.get("primary_seed_id") in multi_seed_ids for item in blend_items),
    )
    check(
        "blend scores sorted desc",
        all(
            blend_items[i]["score"] >= blend_items[i + 1]["score"]
            for i in range(len(blend_items) - 1)
        ),
    )

    mix_res, _ = timed(
        "multi mix (2 movies, live)",
        lambda: client.get(
            f"/api/recommend/multi?ids={multi_seed_ids[0]},{multi_seed_ids[1]}&mode=mix&limit=12&alpha=0.60"
        ),
    )
    check("multi mix status 200", mix_res.status_code == 200, str(mix_res.status_code))
    mix_payload = mix_res.json()
    mix_items = mix_payload.get("items", [])
    check("mix mode echoed", mix_payload.get("mode") == "mix")
    check(
        "mix seeds ordered",
        [s["id"] for s in mix_payload.get("seeds", [])] == multi_seed_ids,
    )
    check("mix items present", len(mix_items) > 0, str(len(mix_items)))
    check(
        "mix excludes all seed ids",
        all(item["id"] not in multi_seed_ids for item in mix_items),
        str([item.get("id") for item in mix_items[:5]]),
    )
    check(
        "mix breakdown matches seed order",
        all(
            [b["movie_id"] for b in item.get("breakdown", [])] == multi_seed_ids
            for item in mix_items
        ),
        str(mix_items[0].get("breakdown") if mix_items else None),
    )
    check(
        "mix differs from blend",
        [i["id"] for i in mix_items] != [i["id"] for i in blend_items]
        or [i["score"] for i in mix_items] != [i["score"] for i in blend_items],
    )

    r = client.get("/api/recommend/multi?ids=337876&mode=blend")
    check(
        "single-id multi returns same shape",
        r.status_code == 200
        and len(r.json().get("seeds", [])) == 1
        and len(r.json().get("items", [])) > 0,
        str(r.status_code),
    )
    r = client.get("/api/recommend/multi?ids=337876,323749&mode=invalid")
    check("invalid multi mode returns 422", r.status_code == 422, str(r.status_code))
    r = client.get("/api/recommend/multi?ids=1,2,3,4,5,6")
    check("more than 5 ids returns 422", r.status_code == 422, str(r.status_code))
    r = client.get("/api/recommend/multi?ids=abc,2")
    check("invalid multi ids return 422", r.status_code == 422, str(r.status_code))
    r = client.get("/api/recommend/multi?ids=999999998,999999999")
    check("unknown multi ids return 404", r.status_code == 404, str(r.status_code))

    print("\n=== 9b-2. Negative seeds (multi exclude_ids) ===")
    neg_res, _ = timed(
        "multi 1 positive + 1 negative",
        lambda: client.get(
            "/api/recommend/multi?ids=337876&exclude_ids=300294&mode=blend&limit=12&alpha=0.60&neg_weight=0.35"
        ),
    )
    check("negative multi status 200", neg_res.status_code == 200, str(neg_res.status_code))
    neg_payload = neg_res.json()
    neg_items = neg_payload.get("items", [])
    neg_seed_ids = [s.get("id") for s in neg_payload.get("negative_seeds", [])]
    check("negative_seeds hydrated", neg_seed_ids == [300294], str(neg_seed_ids))
    check(
        "negative items present and excluded absent",
        len(neg_items) > 0
        and all(item["id"] not in (337876, 300294) for item in neg_items),
        str([item.get("id") for item in neg_items[:5]]),
    )
    check(
        "negative_breakdown returned per item",
        all(
            [b.get("movie_id") for b in item.get("negative_breakdown", [])] == [300294]
            for item in neg_items
        ),
        str(neg_items[0].get("negative_breakdown") if neg_items else None),
    )
    check("neg_weight echoed", abs(float(neg_payload.get("neg_weight", -1)) - 0.35) < 1e-6)

    neg_blend, _ = timed(
        "multi 2 positives + 1 negative",
        lambda: client.get(
            "/api/recommend/multi?ids=337876,323749&exclude_ids=300294&mode=blend&limit=8&alpha=0.60"
        ),
    )
    neg_blend_items = neg_blend.json().get("items", [])
    check(
        "multi positive blend with negative works",
        neg_blend.status_code == 200
        and len(neg_blend_items) > 0
        and all(item["id"] not in (337876, 323749, 300294) for item in neg_blend_items),
        str(neg_blend.status_code),
    )
    r = client.get("/api/recommend/multi?ids=337876&exclude_ids=300294,334079,323749,1")
    check("more than 3 exclude_ids returns 422", r.status_code == 422, str(r.status_code))

    print("\n=== 9d. Mood Tree endpoint ===")
    tree_res = client.get("/api/moods/tree")
    check("mood tree status 200", tree_res.status_code == 200, str(tree_res.status_code))
    tree_payload = tree_res.json()
    mood_nodes = tree_payload.get("nodes", {})
    leaf_nodes = [n for n in mood_nodes.values() if n.get("level") == 3]
    branch_nodes = [n for n in mood_nodes.values() if n.get("level") == 2]
    check("mood tree vectors_ready", tree_payload.get("vectors_ready") is True)
    check("mood tree 6 roots", len(tree_payload.get("roots", [])) == 6, str(len(tree_payload.get("roots", []))))
    check(
        "mood tree 18 branches + >=30 leaves",
        len(branch_nodes) == 18 and len(leaf_nodes) >= 30,
        f"{len(branch_nodes)} branches, {len(leaf_nodes)} leaves",
    )
    check(
        "mood nodes expose query_text metadata without vectors",
        all(
            isinstance(n.get("query_text"), str) and len(n["query_text"]) > 0 and "vector" not in n
            for n in mood_nodes.values()
            if n.get("level") in (2, 3)
        )
        and all("vector" not in n for n in mood_nodes.values()),
    )

    leaf_id = "leaf-time-loops"
    mood_leaf_res, _ = timed(
        "mood leaf balanced (live)",
        lambda: client.get(f"/api/moods/{leaf_id}/movies?limit=18&variant=balanced"),
    )
    mood_leaf_payload = mood_leaf_res.json()
    mood_leaf_items = mood_leaf_payload.get("items", [])
    check(
        "mood leaf movies 200 + non-empty + path",
        mood_leaf_res.status_code == 200
        and len(mood_leaf_items) > 0
        and len(mood_leaf_payload.get("path", [])) == 3,
        str(mood_leaf_res.status_code),
    )

    mood_gems_res = client.get(f"/api/moods/{leaf_id}/movies?limit=12&variant=hidden_gems")
    mood_gems_payload = mood_gems_res.json()
    mood_gems_items = mood_gems_payload.get("items", [])
    check(
        "mood hidden_gems variant honored",
        mood_gems_res.status_code == 200
        and mood_gems_payload.get("variant") == "hidden_gems"
        and len(mood_gems_items) > 0
        and all(
            (item.get("imdb_voting") or 0) >= 500 and (item.get("imdb_rating") or 0) >= 6.5
            for item in mood_gems_items
        ),
        str([(i.get("imdb_rating"), i.get("imdb_voting")) for i in mood_gems_items[:3]]),
    )

    mood_short_res = client.get(f"/api/moods/{leaf_id}/movies?limit=12&max_duration=105")
    mood_short_payload = mood_short_res.json()
    mood_short_items = mood_short_payload.get("items", [])
    check(
        "mood max_duration=105 override honored",
        mood_short_res.status_code == 200
        and len(mood_short_items) > 0
        and all(0 < (item.get("duration") or 9999) <= 105 for item in mood_short_items),
        str([(i.get("title"), i.get("duration")) for i in mood_short_items[:3]]),
    )
    r = client.get("/api/moods/does-not-exist/movies")
    check("mood unknown node returns 404", r.status_code == 404, str(r.status_code))

    print("\n=== 9e. Genre showcase poster paths ===")
    showcase_res = client.get("/api/genres/showcase")
    showcase_genres = {g.get("name"): g for g in showcase_res.json().get("genres", [])}
    for genre_name in ("Drama", "Horror"):
        posters = showcase_genres.get(genre_name, {}).get("posters", [])
        check(
            f"showcase {genre_name} returns 3 non-empty poster paths",
            len(posters) == 3 and all(isinstance(p, str) and p.strip() for p in posters),
            str(posters),
        )

    print("\n=== 9c. Story prompt parser & endpoint ===")
    p_neg = story_engine.parse_prompt("یه فیلم علمی تخیلی که ترسناک نباشه")
    check(
        "Persian negation strips horror",
        "Horror" in p_neg["exclude_genres"] and "ترسناک" not in p_neg["clean_story_query"],
        str(p_neg["exclude_genres"]),
    )
    p_neg_en = story_engine.parse_prompt("A tense thriller, not horror")
    check(
        "English negation strips horror",
        "Horror" in p_neg_en["exclude_genres"]
        and "Thriller" in p_neg_en["genres"]
        and "horror" not in p_neg_en["clean_story_query"].lower(),
        str(p_neg_en["exclude_genres"]),
    )
    p_decade = story_engine.parse_prompt("یه فیلم دهه ۹۰")
    check(
        "Persian decade parsed as 1990-1999",
        p_decade["year_min"] == 1990
        and p_decade["year_max"] == 1999
        and any(c["key"] == "year_min:1990" for c in p_decade["chips"])
        and any(c["key"] == "year_max:1999" for c in p_decade["chips"]),
        f"{p_decade['year_min']}..{p_decade['year_max']}",
    )
    p_after = story_engine.parse_prompt("A space movie after 2015")
    check("after 2015 parsed as year_min", p_after["year_min"] == 2015, str(p_after["year_min"]))
    p_lang = story_engine.parse_prompt("یه فیلم معمایی کره‌ای")
    check(
        "Korean language parsed",
        "ko" in p_lang["languages"] and any(c["key"] == "lang:ko" for c in p_lang["chips"]),
        str(p_lang["languages"]),
    )
    p_anchor = story_engine.parse_prompt("شبیه Inception")
    check(
        "Persian cue + Inception anchor detected",
        any(a["id"] == 337876 and a["title"] == "Inception" for a in p_anchor["anchors"])
        and "Inception" not in p_anchor["clean_story_query"]
        and any(c["key"] == "anchor:337876" for c in p_anchor["chips"]),
        str(p_anchor["anchors"]),
    )
    p_false = story_engine.parse_prompt("her journey through space")
    check(
        "no false positive anchor on common words",
        p_false["anchors"] == [] and len(p_false["chips"]) == 1,
        str(p_false["anchors"]),
    )
    p_intent = story_engine.parse_prompt("یه فیلم کوتاه زیر ۹۰ دقیقه ناشناخته")
    check(
        "short film + hidden gem intents parsed",
        p_intent["allow_shorts"] is True
        and p_intent["max_duration"] is not None
        and p_intent["intent"] == "hidden_gem",
        f"{p_intent['max_duration']}/{p_intent['intent']}",
    )

    inc_idx = engine.index_for_movie_id(337876)
    par_idx = engine.index_for_movie_id(356112)
    dummy_inc = np.asarray(engine.overview[inc_idx], dtype=np.float32)
    dummy_par = np.asarray(engine.overview[par_idx], dtype=np.float32)

    def dummy_encode(text):
        if "کره" in text or "Parasite" in text:
            return dummy_par
        return dummy_inc

    story_engine.encode_fn = dummy_encode
    try:
        story_res, _ = timed(
            "story POST (dummy encoder, live retrieval)",
            lambda: client.post(
                "/api/recommend/story",
                json={
                    "prompt": "A tense heist story that goes wrong, not horror, after 2015",
                    "limit": 8,
                },
            ),
        )
        check("story POST status 200", story_res.status_code == 200, str(story_res.status_code))
        story_payload = story_res.json()
        story_chips = story_payload.get("parsed", {}).get("chips", [])
        story_items = story_payload.get("items", [])
        check(
            "story parsed chips have valid shape",
            isinstance(story_chips, list)
            and len(story_chips) > 0
            and all(
                isinstance(c.get("key"), str)
                and bool(c.get("key"))
                and isinstance(c.get("type"), str)
                and isinstance(c.get("label"), str)
                and isinstance(c.get("disabled"), bool)
                for c in story_chips
            ),
            str(story_chips),
        )
        check("story items non-empty", len(story_items) > 0, str(len(story_items)))
        check(
            "story chip keys include exclusion, year and story",
            any(c["key"] == "exclude_genre:Horror" for c in story_chips)
            and any(c["key"] == "year_min:2015" for c in story_chips)
            and any(c["key"] == "story" for c in story_chips),
            str([c["key"] for c in story_chips]),
        )
        check(
            "story timing keys present",
            set(story_payload.get("timing_ms", {}).keys())
            == {"parse", "encode", "retrieve", "total"},
            str(story_payload.get("timing_ms")),
        )
        check(
            "story items carry card + match fields",
            all(
                item.get("id")
                and item.get("title")
                and "score" in item
                and "story_sim" in item
                and isinstance(item.get("lexical_hit"), bool)
                and isinstance(item.get("match_reasons"), list)
                and len(item["match_reasons"]) > 0
                for item in story_items
            ),
        )
        check(
            "story excludes negated genre and honors year bound",
            all(
                "horror" not in {g.strip().lower() for g in str(item.get("genre") or "").split(",")}
                and (item.get("year") or 0) >= 2015
                for item in story_items
            ),
            str([(item.get("title"), item.get("year"), item.get("genre")) for item in story_items[:3]]),
        )

        r_anchor = client.post(
            "/api/recommend/story",
            json={"prompt": "شبیه Inception", "limit": 6},
        )
        anchor_payload = r_anchor.json()
        check("story anchor status 200", r_anchor.status_code == 200, str(r_anchor.status_code))
        check(
            "story excludes anchor movie and exposes anchor chip",
            any(c["key"] == "anchor:337876" for c in anchor_payload["parsed"]["chips"])
            and len(anchor_payload["items"]) > 0
            and all(item["id"] != 337876 for item in anchor_payload["items"]),
            str([item.get("title") for item in anchor_payload["items"][:3]]),
        )

        r_neg = client.post(
            "/api/recommend/story",
            json={"prompt": "A frightening story, not horror", "limit": 6},
        )
        neg_items = r_neg.json().get("items", [])
        check(
            "story endpoint excludes negated genre",
            r_neg.status_code == 200
            and len(neg_items) > 0
            and all(
                "horror" not in {g.strip().lower() for g in str(item.get("genre") or "").split(",")}
                for item in neg_items
            ),
            str([item.get("title") for item in neg_items[:3]]),
        )

        r_gem = client.post(
            "/api/recommend/story",
            json={"prompt": "hidden gem", "limit": 8},
        )
        gem_items = r_gem.json().get("items", [])
        check(
            "hidden_gem quality floor enforced",
            r_gem.status_code == 200
            and len(gem_items) > 0
            and all(
                (item.get("imdb_voting") or 0) >= 500
                and (item.get("imdb_rating") or 0) >= 6.5
                for item in gem_items
            ),
            str([
                (item.get("title"), item.get("imdb_voting"), item.get("imdb_rating"))
                for item in gem_items[:3]
            ]),
        )

        r_short_genre = client.post(
            "/api/recommend/story",
            json={"prompt": "A mystery story", "limit": 8},
        )
        short_genre_items = r_short_genre.json().get("items", [])
        check(
            "short story enforces positive genre filter",
            r_short_genre.status_code == 200
            and len(short_genre_items) > 0
            and all(
                "mystery" in {g.strip().lower() for g in str(item.get("genre") or "").split(",")}
                for item in short_genre_items
            ),
            str([
                (item.get("title"), item.get("genre"))
                for item in short_genre_items[:3]
            ]),
        )

        r_year = client.post(
            "/api/recommend/story",
            json={"prompt": "A dream heist story before 1960", "limit": 5},
        )
        year_items = r_year.json().get("items", [])
        r_year_off = client.post(
            "/api/recommend/story",
            json={
                "prompt": "A dream heist story before 1960",
                "limit": 5,
                "disabled_constraints": ["year_max:1960"],
            },
        )
        year_off_payload = r_year_off.json()
        year_off_chips = {
            c["key"]: c for c in year_off_payload.get("parsed", {}).get("chips", [])
        }
        year_off_items = year_off_payload.get("items", [])
        check(
            "story year filter enforced",
            r_year.status_code == 200
            and len(year_items) > 0
            and all((item.get("year") or 0) <= 1960 for item in year_items),
            str([(item.get("title"), item.get("year")) for item in year_items[:3]]),
        )
        check(
            "disabled_constraints flags chip and relaxes filter",
            r_year_off.status_code == 200
            and year_off_chips.get("year_max:1960", {}).get("disabled") is True
            and len(year_off_items) > 0
            and any((item.get("year") or 0) > 1960 for item in year_off_items),
            str([(item.get("title"), item.get("year")) for item in year_off_items[:3]]),
        )

        r_empty = client.post("/api/recommend/story", json={"prompt": "   "})
        check("story empty prompt rejected", r_empty.status_code == 422, str(r_empty.status_code))
        r_long = client.post("/api/recommend/story", json={"prompt": "x" * 1001})
        check("story long prompt rejected", r_long.status_code == 422, str(r_long.status_code))
        r_limit = client.post(
            "/api/recommend/story", json={"prompt": "space story", "limit": 31}
        )
        check("story limit out of range rejected", r_limit.status_code == 422, str(r_limit.status_code))
    finally:
        story_engine.encode_fn = None

    story_page = client.get("/story")
    check(
        "GET /story serves SPA with story shell",
        story_page.status_code == 200
        and "CineVault" in story_page.text
        and "story.css" in story_page.text
        and 'id="story-view"' in story_page.text,
        str(story_page.status_code),
    )

    print("\n=== 10. Limits / validation / SPA routes ===")
    r = client.get("/api/movies/2/similar?limit=50")
    check("limit clamped or rejected", r.status_code == 422 or len(r.json().get("items", [])) <= 30)
    r = client.get("/api/movies/2/similar?alpha=2.0")
    check("alpha out of range rejected", r.status_code == 422)
    r = client.get("/api/movies/999999999/similar")
    check("unknown movie returns 404", r.status_code == 404)

    for path in ["/", "/movie/2", "/recommend", "/recommend/2", "/genres", "/genres/Drama", "/genres/Science%20Fiction", "/moods"]:
        rr = client.get(path)
        check(f"{path} serves SPA", rr.status_code == 200 and "CineVault" in rr.text)

    print("\n=== 11. Latency summary (CPU) ===")
    print(f"    detail (cached recs):      {detail_ms:.1f} ms")
    print(f"    similar alpha=0.7 (live):  {sim_ms:.1f} ms")
    print(f"    similar alpha=0.6 (cache): {hit_ms:.1f} ms")

    conn.close()

print(f"\n{'=' * 56}")
print(f"RESULT: {PASS} passed, {FAIL} failed")
print("=" * 56)
sys.exit(1 if FAIL else 0)
