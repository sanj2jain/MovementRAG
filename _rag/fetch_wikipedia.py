#!/usr/bin/env python3
"""OPTIONAL STEP 0 OF THE PIPELINE: download background knowledge from Wikipedia.

For every title listed under [topics.*].wikipedia in rag_config.toml, fetch the page's lead section
(its opening paragraphs, the "abstract") and cache it in _rag/external/wikipedia_topics.json.
build_chunks.py then turns each abstract into a chunk with a "(Wikipedia)" label and the page URL,
so the chat can cite Wikipedia alongside your own notes.

Only titles not already in the cache are fetched; pass --refresh to re-fetch all.
Usage:  python3 _rag/fetch_wikipedia.py [--refresh]
No account or API key is needed; requests carry a generic User-Agent and pause between batches.
"""
import json, sys, time, tomllib, urllib.error, urllib.parse, urllib.request
from pathlib import Path

RAG = Path(__file__).resolve().parent
VAULT = RAG.parent
API = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "MovementRAG-builder/1.0 (personal research notes)"}


def api(params):
    """Call the MediaWiki API; on HTTP 429 (too many requests) wait and retry, up to 6 times."""
    params = {**params, "format": "json", "formatversion": "2"}
    url = API + "?" + urllib.parse.urlencode(params)
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 5:
                raise
            wait = 20 * (attempt + 1)
            print(f"  rate-limited, waiting {wait}s")
            time.sleep(wait)


def main():
    cfg = tomllib.loads((RAG / "rag_config.toml").read_text())
    cache_path = VAULT / cfg["sources"]["wikipedia_cache"]
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}

    wanted = {}  # query title -> [topics]
    for topic, t in cfg["topics"].items():
        for title in t.get("wikipedia", []):
            wanted.setdefault(title, []).append(topic)

    refresh = "--refresh" in sys.argv
    todo = [t for t in wanted if refresh or t not in cache]
    print(f"{len(wanted)} pages in config, fetching {len(todo)}")

    for i in range(0, len(todo), 20):  # exintro is limited to 20 pages per request
        batch = todo[i:i + 20]
        # extracts+exintro+explaintext = the lead section as plain text; info+inprop=url = page URL;
        # pageprops tells us if a title is a disambiguation page ("Mercury" → planet, element, god…)
        q = api(dict(action="query", prop="extracts|info|pageprops", exintro=1, explaintext=1,
                     inprop="url", redirects=1, titles="|".join(batch)))["query"]
        # Wikipedia may rename the title we asked for (capitalisation, redirects such as
        # "Hip hop dance" → "Hip-hop dance"); follow those hops to find the page we actually got
        hop = {x["from"]: x["to"] for x in q.get("normalized", []) + q.get("redirects", [])}
        pages = {p["title"]: p for p in q["pages"]}
        for title in batch:
            t = title
            for _ in range(3):
                t = hop.get(t, t)
            p = pages.get(t, {})
            if not p or p.get("missing") or p.get("invalid"):
                print(f"  MISSING      {title}")
                cache[title] = {"status": "missing"}
                continue
            if "disambiguation" in p.get("pageprops", {}):
                print(f"  DISAMBIG     {title}")
                cache[title] = {"status": "disambiguation"}
                continue
            extract = (p.get("extract") or "").strip()
            cache[title] = {"status": "ok" if extract else "empty", "title": p["title"],
                            "url": p["fullurl"], "abstract": extract}
        time.sleep(3)                  # be polite to Wikipedia between batches

    # topics always come from the current config, not the cache (and titles removed from the
    # config are dropped from the cache)
    for title, entry in cache.items():
        entry["topics"] = wanted.get(title, [])
    cache = {k: v for k, v in cache.items() if k in wanted}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2))
    ok = sum(v["status"] == "ok" for v in cache.values())
    print(f"cached {ok}/{len(cache)} pages with abstracts -> {cache_path.relative_to(VAULT)}")


if __name__ == "__main__":
    main()
