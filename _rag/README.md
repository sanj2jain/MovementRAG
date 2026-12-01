# MovementRAG → ChromaDB

The vault is turned into `chunks.jsonl` (one `{"id", "document", "metadata"}` per line),
which is then loaded into a ChromaDB collection called `movement`. This folder is never chunked itself.

## Rebuild

```bash
python3 _rag/fetch_wikipedia.py      # only fetches Wikipedia pages not cached yet
python3 _rag/build_chunks.py         # rewrites _rag/chunks.jsonl
python3 _rag/load_chroma.py          # needs: pip install chromadb; syncs and removes stale chunks
python3 _rag/load_chroma.py --query "who renamed punking?" --where '{"topic_waacking": true}'
```

## Adding things later

- **A new style or topic:** add a `[topics.<name>]` block to `rag_config.toml` with its `tags`, `files`,
  `headings` and `wikipedia` titles. Every chunk then gets a `topic_<name>` true/false field.
- **More Wikipedia pages:** add the titles to a topic's `wikipedia = [...]` list, then run `fetch_wikipedia.py`.
- **Your own quotes:** one JSON object per line in `manual/quotes.jsonl`:
  ```json
  {"text": "Waacking is arm, punking is feeling.", "people": ["Viktor Manoel"], "topics": ["waacking"], "source_file": "Viktor Manoel.md", "updated": "2023-06-10"}
  ```
- **Other external links (articles, videos, papers):** one per line in `manual/external_links.jsonl`:
  ```json
  {"title": "Article title", "url": "https://…", "text": "Summary or abstract in your words", "topics": ["anthropology"], "doc_type": "reference"}
  ```
  Optional fields for both files: `id`, `section`, `tags` (list), `person_name`, `doc_type`, `updated`.
