#!/usr/bin/env python3
"""STEP 2 OF THE PIPELINE: put the chunks (and the CultureTube videos) into a vector database.

What happens here:
  An *embedding model* (bge-small) turns each chunk's text into a list of 384 numbers, a point in
  "meaning space", where passages about similar things sit close together. ChromaDB stores those
  vectors next to the text and metadata. Later, rag.py embeds the user's question the same way
  and asks ChromaDB for the nearest chunks. That is "semantic search": "who renamed punking?"
  finds the waacking origins section even without matching keywords.

  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # once
  python3 _rag/load_chroma.py                # sync both collections (upsert + delete stale)
  python3 _rag/load_chroma.py --reset        # rebuild from scratch (needed after changing [embedding].model)
  python3 _rag/load_chroma.py --only notes   # or: --only videos
  python3 _rag/load_chroma.py --query "who renamed punking to waacking?" --where '{"topic_waacking": true}'
  python3 _rag/load_chroma.py --query "kathak footwork" --videos

Collections (a "collection" is like a table; names come from rag_config.toml):
  movement     _rag/chunks.jsonl (notes, Wikipedia abstracts, people profiles), built by build_chunks.py
  culturetube  one record per CultureTube video: title | topic | subcategory | category | type | channel

The database lives in _rag/chroma_db/ (a folder of files, no server needed). It is generated
data: deleting it is safe, and `load_chroma.py --reset` recreates it in about a minute.

The embedding model is [embedding].model. bge-small reads ~380 words per chunk, which covers every
chunk build_chunks.py makes; Chroma's default model reads only ~200. Loading and searching must use
the same model (vectors from different models can't be compared), so the model name is stored in
the collection and checked.
"""
import argparse
import json
from pathlib import Path

from rag import CFG, RAG, VAULT, chroma, embedder

# CultureTube's short type tags -> readable words that help the search ("tutorial", "documentary")
FACETS = {"doc": "documentary", "perf": "performance", "learn": "tutorial", "hist": "history", "lec": "lecture"}


def open_collection(name, reset):
    """Get or create a collection that uses cosine distance and the configured embedding model."""
    client, model = chroma(), CFG["embedding"]["model"]
    if reset:
        try:
            client.delete_collection(name)
        except Exception:
            pass
    # "hnsw:space": "cosine" -> distances run from 0 (same meaning) to 2 (opposite); in practice
    # good matches here are ~0.1–0.35. rag_config's max_distance cut-offs use this scale.
    col = client.get_or_create_collection(name, embedding_function=embedder(),
                                          metadata={"hnsw:space": "cosine", "embedding_model": model})
    built = (col.metadata or {}).get("embedding_model", model)
    if built != model:
        raise SystemExit(f"{name!r} was built with {built!r}; [embedding].model is {model!r}. Rerun with --reset")
    return col


def sync(col, ids, docs, metas, label):
    """Make the collection match exactly these records.

    upsert = insert new IDs and overwrite existing ones (ChromaDB re-embeds the text).
    Records whose IDs no longer exist (a deleted note, a renamed heading) are removed, so the chat
    never cites text that is gone.
    """
    new = set(ids)
    stale = [i for i in col.get(include=[])["ids"] if i not in new]
    if stale:
        col.delete(ids=stale)
    B = 256                                     # embed in batches to keep memory use flat
    for i in range(0, len(ids), B):
        col.upsert(ids=ids[i:i + B], documents=docs[i:i + B], metadatas=metas[i:i + B])
        print(f"  {label}: upserted {min(i + B, len(ids))}/{len(ids)}", end="\r")
    print(f"\n  {col.count()} records in {col.name!r} ({len(stale)} stale removed)")


def load_notes(reset):
    """chunks.jsonl -> the "movement" collection (text = chunk document, metadata as built)."""
    path = VAULT / CFG["build"]["output"]
    recs = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    col = open_collection(CFG["build"]["collection"], reset)
    sync(col, [r["id"] for r in recs], [r["document"] for r in recs], [r["metadata"] for r in recs], "notes")


def culturetube_path() -> Path:
    """[culturetube].videos may be absolute or relative to the vault (default: the GitHub repo)."""
    p = Path(CFG["culturetube"]["videos"])
    return p if p.is_absolute() else (VAULT / p).resolve()


def load_videos(reset):
    """CultureTube's data/videos.json -> the "culturetube" collection (one record per video)."""
    path = culturetube_path()
    if not path.exists():
        print(f"  CultureTube catalog not found at {path}; skipping (set [culturetube].videos)")
        return
    vids = json.loads(path.read_text(encoding="utf-8"))
    ids, docs, metas = [], [], []
    for v in vids:
        types = [FACETS[t] for t in v.get("tags", []) if t in FACETS]
        ids.append(f"yt__{v['id']}")
        # The searchable text: title plus where the video sits in CultureTube's taxonomy. The topic
        # words matter: "Capoeira Tutorial Basics: Ginga | Capoeira | Latin American & Caribbean …"
        docs.append(" | ".join(x for x in [v["title"], v["topic"], v["subcategory"], v["category"],
                                            ", ".join(types), f"channel: {v.get('channel') or ''}"] if x))
        # Metadata is what the chat shows (title, link, length) and what the topic link is built from
        metas.append({"id": v["id"], "url": v["url"], "title": v["title"], "channel": v.get("channel") or "",
                      "duration": int(v.get("duration") or 0), "category": v["category"],
                      "subcategory": v["subcategory"], "topic": v["topic"], "types": ",".join(types),
                      "curated": "curated" in v.get("tags", []), "thumbnail": v.get("thumbnail") or ""})
    sync(open_collection(CFG["culturetube"]["collection"], reset), ids, docs, metas, "videos")


def query(text, where, n, videos):
    """Debug helper: show the n nearest records and their distances for a test question."""
    name = CFG["culturetube"]["collection"] if videos else CFG["build"]["collection"]
    col = chroma().get_collection(name, embedding_function=embedder())
    res = col.query(query_texts=[text], n_results=n, where=json.loads(where) if where else None)
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        tag = meta.get("url") if videos else f"{meta['source_file']} | {meta['doc_type']} | {meta['topics']}"
        print(f"\n[{dist:.3f}] {tag}\n  " + doc[:300].replace("\n", "\n  "))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="drop and rebuild the collection(s)")
    ap.add_argument("--only", choices=["notes", "videos"])
    ap.add_argument("--query", help="run a test query instead of loading")
    ap.add_argument("--where", help='metadata filter as JSON, e.g. {"topic_hiphop": true}')
    ap.add_argument("--videos", action="store_true", help="query the CultureTube collection")
    ap.add_argument("-n", type=int, default=5)
    a = ap.parse_args()
    if a.query:
        return query(a.query, a.where, a.n, a.videos)
    print(f"ChromaDB at {VAULT / CFG['embedding']['db']} · embedding model {CFG['embedding']['model']!r}")
    if a.only in (None, "notes"):
        load_notes(a.reset)
    if a.only in (None, "videos"):
        load_videos(a.reset)


if __name__ == "__main__":
    main()
