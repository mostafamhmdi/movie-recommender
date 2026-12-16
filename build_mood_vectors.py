"""Offline builder for Mood Tree embeddings.

Loads the local Qwen3-Embedding-0.6B model once, encodes the ``query_text`` of
every Level-2 branch and Level-3 leaf in ``mood_tree.py`` using the exact same
query prompt / 512-dim Matryoshka L2-normalized space as Story Search, and
writes ``vector_store/mood_embeddings.json``.
"""

from __future__ import annotations

import json
import os
import sys
import time

from mood_tree import ENCODED_NODE_IDS, MOOD_NODES
from recommender import RecommenderEngine
from story_search import StorySearchEngine


def main() -> int:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    engine = RecommenderEngine(base_dir=base_dir)
    if not engine.load():
        print(f"ERROR: recommender engine failed to load: {engine.error}")
        return 1

    story = StorySearchEngine(engine)
    if not story.model_found:
        print("ERROR: local 'qwen 0.6' model folder was not found.")
        return 1

    print(
        f"Encoding {len(ENCODED_NODE_IDS)} mood nodes "
        f"({sum(1 for n in MOOD_NODES.values() if n['level'] == 2)} branches + "
        f"{sum(1 for n in MOOD_NODES.values() if n['level'] == 3)} leaves) "
        f"into {story.dim}-dim vectors..."
    )
    started = time.perf_counter()
    payload: dict[str, list[float]] = {}
    for index, node_id in enumerate(ENCODED_NODE_IDS, start=1):
        node = MOOD_NODES[node_id]
        vec = story.encode_query(node["query_text"])
        payload[node_id] = [round(float(x), 5) for x in vec.ravel()]
        if index % 6 == 0 or index == len(ENCODED_NODE_IDS):
            print(f"  [{index:02d}/{len(ENCODED_NODE_IDS)}] {node_id}")

    out_dir = os.path.join(base_dir, "vector_store")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "mood_embeddings.json")
    tmp_path = out_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    os.replace(tmp_path, out_path)

    elapsed = time.perf_counter() - started
    size_kb = os.path.getsize(out_path) / 1024.0
    print(
        f"Wrote {len(payload)} vectors to {out_path} "
        f"({size_kb:.1f} KB) in {elapsed:.1f}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
