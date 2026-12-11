import sys
import time

import numpy as np
import sqlite3

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from fastapi.testclient import TestClient  # noqa: E402

from app import app  # noqa: E402
from recommender import engine  # noqa: E402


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
        top_batch = []
        scores_row = batch_scores[row].copy()
        k = min(10, scores_row.shape[0])
        part = np.argpartition(scores_row, -k)[-k:]
        order = part[np.argsort(-scores_row[part])]
        for col in order:
            rec_id = int(engine.v2m[col])
            if rec_id > 0:
                top_batch.append((rec_id, float(scores_row[col])))
        top_batch = top_batch[: len(live)]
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

    print("\n=== 10. Limits / validation / SPA routes ===")
    r = client.get("/api/movies/2/similar?limit=50")
    check("limit clamped or rejected", r.status_code == 422 or len(r.json().get("items", [])) <= 30)
    r = client.get("/api/movies/2/similar?alpha=2.0")
    check("alpha out of range rejected", r.status_code == 422)
    r = client.get("/api/movies/999999999/similar")
    check("unknown movie returns 404", r.status_code == 404)

    for path in ["/", "/movie/2", "/recommend", "/recommend/2"]:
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
