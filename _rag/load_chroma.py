#!/usr/bin/env python3
"""Load _rag/chunks.jsonl into a persistent ChromaDB collection (and optionally query it).

  pip install chromadb                       # once
  python3 _rag/load_chroma.py                # sync: upsert all chunks, delete stale ones
  python3 _rag/load_chroma.py --model bge    # use BAAI/bge-small-en-v1.5 (needs sentence-transformers)
  python3 _rag/load_chroma.py --query "who renamed punking to waacking?" --where '{"topic_waacking": true}'

Chroma's default embedding model (all-MiniLM-L6-v2) reads only ~200 words per chunk;
bge-small reads ~380, which covers every chunk this build makes. Use the same --model
for loading and querying. Switching models needs --reset (vectors are not comparable).
"""
import argparse, json, tomllib
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

RAG = Path(__file__).resolve().parent
VAULT = RAG.parent
CFG = tomllib.loads((RAG / "rag_config.toml").read_text())


def embedder(name):
    if name == "default":
        return embedding_functions.DefaultEmbeddingFunction()
    model = {"bge": "BAAI/bge-small-en-v1.5"}.get(name, name)
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(RAG / "chroma_db"))
    ap.add_argument("--model", default="default", help="default | bge | any sentence-transformers model id")
    ap.add_argument("--reset", action="store_true", help="drop and rebuild the collection")
    ap.add_argument("--query", help="run a test query instead of loading")
    ap.add_argument("--where", help='metadata filter as JSON, e.g. {"topic_hiphop": true}')
    ap.add_argument("-n", type=int, default=5)
    a = ap.parse_args()

    client = chromadb.PersistentClient(path=a.db)
    name = CFG["build"]["collection"]
    ef = embedder(a.model)

    if a.query:
        col = client.get_collection(name, embedding_function=ef)
        res = col.query(query_texts=[a.query], n_results=a.n,
                        where=json.loads(a.where) if a.where else None)
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            print(f"\n[{dist:.3f}] {meta['source_file']} | {meta['doc_type']} | {meta['topics']}")
            print("  " + doc[:300].replace("\n", "\n  "))
        return

    if a.reset:
        try:
            client.delete_collection(name)
        except Exception:
            pass
    col = client.get_or_create_collection(name, embedding_function=ef,
                                          metadata={"hnsw:space": "cosine", "embedding_model": a.model})
    if col.metadata and col.metadata.get("embedding_model", a.model) != a.model:
        raise SystemExit(f"collection was built with {col.metadata['embedding_model']!r}; "
                         f"rerun with --model {col.metadata['embedding_model']} or --reset")

    records = [json.loads(l) for l in (VAULT / CFG["build"]["output"]).open(encoding="utf-8") if l.strip()]
    new_ids = {r["id"] for r in records}
    stale = [i for i in col.get(include=[])["ids"] if i not in new_ids]
    if stale:
        col.delete(ids=stale)

    B = 200
    for i in range(0, len(records), B):
        batch = records[i:i + B]
        col.upsert(ids=[r["id"] for r in batch],
                   documents=[r["document"] for r in batch],
                   metadatas=[r["metadata"] for r in batch])
        print(f"  upserted {min(i + B, len(records))}/{len(records)}", end="\r")
    print(f"\n{col.count()} chunks in collection {name!r} at {a.db} ({len(stale)} stale removed)")


if __name__ == "__main__":
    main()
