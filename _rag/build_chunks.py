#!/usr/bin/env python3
"""STEP 1 OF THE PIPELINE: turn the notes into "chunks" that a vector database can search.

Why chunks? A language model can only read a limited amount of text per question, and search
works best on short, focused passages. So every note is cut into pieces of at most ~250 words,
following its headings, and each piece gets a label ("Kathak > Taal Theory") plus metadata
(topic flags, people mentioned, source file, URL) that the app can filter on later.

Reads   : notes/**/*.md, the Wikipedia cache (_rag/external/wikipedia_topics.json),
          _rag/external/indian_dances.json, and hand-written records in _rag/manual/*.jsonl
Writes  : _rag/chunks.jsonl, one {"id", "document", "metadata"} object per line
Usage   : python3 _rag/build_chunks.py
Settings: _rag/rag_config.toml ([build] sizes, [sources], [doc_types], [people], [topics])
Next    : python3 _rag/load_chroma.py  (embeds the chunks into ChromaDB)

One output line looks like:
  {"id": "kathak__taal-theory-teentaal-the-16-beat-cycle__0",
   "document": "Kathak > Taal Theory > Teentaal, The 16-Beat Cycle\\n\\nThe most common taal ...",
   "metadata": {"source_file": "notes/indian-dance/Kathak.md", "topic_indian": true, ...}}

Two rules keep ChromaDB happy: every metadata value is a str / int / float / bool (never None or
a list), and every chunk has the same metadata keys, so filters like {"topic_indian": True} behave
the same on every record. validate() at the bottom checks both.

The chunk ID is built from the file name + heading path + a counter. Because of that, renaming a
note or a heading changes the IDs, and the question set (_rag/questions) points at those IDs.
"""
import fnmatch, json, re, subprocess, sys, tomllib, unicodedata
from datetime import date
from pathlib import Path

RAG = Path(__file__).resolve().parent      # .../MovementRAG/_rag
VAULT = RAG.parent                         # .../MovementRAG (all paths in the config are relative to this)
CFG = tomllib.loads((RAG / "rag_config.toml").read_text())
MAX_W = CFG["build"]["max_words"]          # largest chunk body (words); ~250 words ≈ 330 tokens
MIN_W = CFG["build"]["min_words"]          # smaller pieces get merged into a neighbour
TOPICS = CFG["topics"]  # ordered as in the file; the first matching topic becomes "primary_topic"


# ------------------------------------------------------------------ helpers
def words(s):
    return len(s.split())


def slug(s, n=60):
    """'Teentaal, The 16-Beat Cycle' -> 'teentaal-the-16-beat-cycle' (used inside chunk IDs)."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()   # drop accents: Limón -> Limon
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:n] or "x"


def match_any(path, globs):
    """True if a vault-relative path matches any glob, e.g. "notes/waacking/**"."""
    return any(fnmatch.fnmatch(path, g) for g in globs)


def note_title(rel):
    """Fallback title from the file name; leading numbers/underscores ("00_", "_04 ") are dropped."""
    stem = Path(rel).stem
    return re.sub(r"^[_\d]+[_ ]*", "", stem).strip() or stem


def parse_frontmatter(text):
    """Split the '---' block at the top of a note from its body.

    Returns (fields, tags, body). Only the simple `key: value` form used in these notes is parsed;
    tags are written as `tags: [kathak, indian-dance]`.
    """
    text = text.lstrip("﻿")            # some notes start with an invisible byte-order mark
    fm = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            for line in text[3:end].splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    fm[k.strip()] = v.strip()
            text = text[end + 4:]
    tags = [t.strip().strip("'\"") for t in fm.get("tags", "").strip("[]").split(",") if t.strip()]
    return fm, tags, text


# [[Note]], [[Note|shown text]], [[Note#Heading|shown text]] and ![[embeds]]
WIKILINK = re.compile(r"!?\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|([^\]]+))?\]\]")


def clean(text):
    """Strip Obsidian/markdown syntax that adds noise to embeddings. Returns (text, links).

    "See [[Kathak|the Kathak note]]" becomes "See the Kathak note", and "Kathak" is returned in
    `links` so the chunk still records which notes it pointed to.
    """
    links = []

    def repl(m):
        links.append(m.group(1).strip())
        return (m.group(2) or m.group(1)).strip()

    text = WIKILINK.sub(repl, text)
    text = re.sub(r"\*\*|__", "", text)                              # bold markers
    text = re.sub(r"^\s*-{3,}\s*$", "", text, flags=re.M)          # horizontal rules
    text = re.sub(r"^\s*\|?\s*:?-{3,}.*$", "", text, flags=re.M)    # table separator rows
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), links


def updated_for(rel, fm):
    """Date a note was last updated: front matter `updated:`, else a date in the file name, else mtime."""
    if fm.get("updated"):
        return fm["updated"]
    m = re.search(r"(20\d\d)[_-](\d\d)[_-](\d\d)", rel)
    if m:
        return "-".join(m.groups())
    return date.fromtimestamp((VAULT / rel).stat().st_mtime).isoformat()


# ------------------------------------------------------------------ people
# Each chunk gets a "people" field listing the people it mentions, so you can filter or analyse
# by person later. Names come from [people].aliases in the config, person notes, and the
# Notable Pioneers tables.

def build_people(table_names):
    """Return (canon, rx): canon maps every spelling to one canonical name; rx finds them in text."""
    canon = {}  # surface form -> canonical name, e.g. "Michaelangelo" -> "Michael Don Harris"
    for name, aliases in CFG["people"]["aliases"].items():
        canon[name] = name
        for a in aliases:
            canon[a] = name
    for f in CFG["doc_types"]["person_files"]:
        canon.setdefault(note_title(f), note_title(f))
    for name in set(CFG["people"]["file_people"].values()):
        canon.setdefault(name, name)
    for name in table_names:          # only multi-word names, to avoid false hits
        if len(name.split()) >= 2:
            canon.setdefault(name, name)
    # longest forms first, so "Martha Graham" wins over "Graham"
    forms = sorted(canon, key=len, reverse=True)
    rx = re.compile(r"(?<![\w@])(" + "|".join(re.escape(f) for f in forms) + r")(?!\w)")
    return canon, rx


def find_people(text, canon, rx):
    out = []
    for m in rx.finditer(text):
        n = canon[m.group(1)]
        if n not in out:
            out.append(n)
    return out


# ------------------------------------------------------------------ topics
# A chunk can belong to several topics. A note gets a topic if its front-matter tags or its path
# match the topic's `tags` / `files` in the config; a single section can also get a topic from its
# heading (e.g. a "Popping" heading inside a general note gets street_styles).

def note_topics(rel, tags):
    found = []
    for name, t in TOPICS.items():
        if set(tags) & set(t.get("tags", [])) or match_any(rel, t.get("files", [])):
            found.append(name)
    return found


def heading_topics(section):
    s = section.lower()
    return [name for name, t in TOPICS.items() if any(k in s for k in t.get("headings", []))]


def topic_fields(topics):
    """Topic metadata: "topics" (comma list), "primary_topic", and one true/false flag per topic.

    The flags exist because ChromaDB filters can't search inside a comma-separated string, but
    they can test {"topic_waacking": True}. The chat's topic dropdown uses exactly this.
    """
    topics = [t for t in TOPICS if t in topics]  # config order, deduped
    meta = {"topics": ",".join(topics), "primary_topic": topics[0] if topics else "general"}
    for name in TOPICS:
        meta[f"topic_{name}"] = name in topics
    return meta


# ------------------------------------------------------------------ splitting
# How a note becomes chunks:
#   1. sections()        cut the body at markdown headings, remembering the heading path
#   2. section_chunks()  keep a whole top-level section together if it fits in MAX_W words,
#                        otherwise split per sub-section, and pack() long text by paragraphs
#   3.                   merge pieces smaller than MIN_W into a neighbour (tiny chunks search badly)

def paragraphs(text):
    """Blank-line separated blocks; tables and lists stay together."""
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def split_long_block(block):
    """Split one block that is over MAX_W: tables by rows (header repeated), else by lines."""
    lines = block.splitlines()
    is_table = sum(l.lstrip().startswith("|") for l in lines) >= len(lines) * 0.6
    head = lines[:1] if is_table else []          # repeat a table's header row in every piece
    body = lines[1:] if is_table else lines
    out, cur = [], []
    for line in body:
        if cur and words("\n".join(head + cur + [line])) > MAX_W:
            out.append("\n".join(head + cur))
            cur = []
        cur.append(line)
    if cur:
        out.append("\n".join(head + cur))
    # a single line can still be huge (e.g. a '·' separated list): split on words
    final = []
    for piece in out:
        w = piece.split(" ")
        if words(piece) <= MAX_W * 1.5:
            final.append(piece)
        else:
            for i in range(0, len(w), MAX_W):
                final.append(" ".join(w[i:i + MAX_W]))
    return final


def pack(text):
    """Greedy-pack paragraphs into pieces of at most MAX_W words (never splitting a paragraph
    unless that paragraph alone is too long)."""
    pieces, cur = [], []
    for p in paragraphs(text):
        blocks = split_long_block(p) if words(p) > MAX_W else [p]
        for b in blocks:
            if cur and words("\n\n".join(cur + [b])) > MAX_W:
                pieces.append("\n\n".join(cur))
                cur = []
            cur.append(b)
    if cur:
        pieces.append("\n\n".join(cur))
    return pieces


HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")      # "## Taal Theory" -> level 2, "Taal Theory"


def sections(body):
    """Return (level, heading_path, text) for every heading block in reading order.

    heading_path joins the open headings: a "### Teentaal" under "## Taal Theory" gives
    "Taal Theory > Teentaal". Lines inside ``` code fences are never treated as headings.
    """
    path, out, buf, level = [], [], [], 0
    in_code = False

    def flush():
        if any(l.strip() for l in buf):
            out.append((level, " > ".join(h for _, h in path), "\n".join(buf)))

    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        m = None if in_code else HEADING.match(line)
        if m:
            flush()
            buf = []
            level = len(m.group(1))
            # close any headings at the same or deeper level, then open this one
            path = [(l, h) for l, h in path if l < level] + [(level, m.group(2).strip())]
        else:
            buf.append(line)
    flush()
    return out


def section_chunks(body):
    """Return [(section_path, text)] following the chunking rules described above."""
    secs = sections(body)
    if not secs:
        return []
    levels = sorted({l for l, _, _ in secs if l > 0})
    top = levels[0] if levels else 0              # usually 2 ("##"), since "#" is the title

    # group blocks under each top-level heading
    groups = []
    for lvl, path, text in secs:
        if lvl <= top or not groups:
            groups.append([(lvl, path, text)])
        else:
            groups[-1].append((lvl, path, text))

    # a whole top-level section becomes one chunk if it fits; otherwise one or more per sub-section
    raw = []
    for g in groups:
        top_path = g[0][1]
        whole = "\n\n".join(
            (("### " + p.split(" > ")[-1] + "\n") if i and p != top_path else "") + t
            for i, (_, p, t) in enumerate(g))
        if words(whole) <= MAX_W:
            raw.append((top_path, whole))
        else:
            for _, p, t in g:
                for piece in pack(t):
                    raw.append((p, piece))

    # merge tiny chunks forward (or backward for the last one) within the same top section
    merged = []
    i = 0
    while i < len(raw):
        path, text = raw[i]
        while words(text) < MIN_W and i + 1 < len(raw) and \
                raw[i + 1][0].split(" > ")[0] == path.split(" > ")[0] and \
                words(text) + words(raw[i + 1][1]) <= MAX_W:
            nxt_path, nxt = raw[i + 1]
            label = nxt_path.split(" > ")[-1]
            text = text + ("\n\n" + label + "\n" if nxt_path != path else "\n\n") + nxt
            i += 1
        if words(text) < MIN_W and merged and merged[-1][0].split(" > ")[0] == path.split(" > ")[0] \
                and words(merged[-1][1]) + words(text) <= MAX_W:
            merged[-1] = (merged[-1][0], merged[-1][1] + "\n\n" + text)
        else:
            merged.append((path, text))
        i += 1

    # runs of tiny top-level sections (e.g. one-line syllabus headings): join them
    final = []
    for path, text in merged:
        if final and words(text) < MIN_W and words(final[-1][1]) < MAX_W // 2 \
                and words(final[-1][1]) + words(text) <= MAX_W:
            ppath, ptext = final[-1]
            final[-1] = (f"{ppath}; {path}" if path else ppath,
                         ptext + "\n\n" + (path.split(" > ")[-1] + "\n" if path else "") + text)
        else:
            final.append((path, text))
    return final


# ------------------------------------------------------------------ records
# Every chunk starts from these defaults, so all records share the same metadata keys.
BASE_KEYS = dict(source_file="", title="", section="", chunk_index=0, doc_type="",
                 source_kind="", tags="", people="", links="", person_name="",
                 region="", url="", updated="", word_count=0)


class Builder:
    """Collects chunk records and gives each a unique ID: <id_base>__<n> (n counts from 0)."""

    def __init__(self):
        self.records, self.ids = [], {}

    def add(self, id_base, header, text, meta, topics):
        body = text.strip()
        if not body:
            return
        n = self.ids.get(id_base, 0)
        self.ids[id_base] = n + 1
        # The header ("Title > Section") is part of the embedded text: it tells the search what
        # the passage is about even when the body never repeats the note's name.
        doc = f"{header}\n\n{body}" if header else body
        m = {**BASE_KEYS, **meta, **topic_fields(topics)}
        m["chunk_index"] = n
        m["word_count"] = words(body)
        self.records.append({"id": f"{id_base}__{n}", "document": doc, "metadata": m})


def table_rows(text):
    """Parse markdown tables -> list of (header_cells, row_cells)."""
    rows, header = [], None
    for line in text.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            header = None                       # a non-table line ends the current table
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if re.fullmatch(r"[\s:|-]+", s):        # the |---|---| separator row
            continue
        if header is None:
            header = cells
        else:
            rows.append((header, cells))
    return rows


def strip_md(s):
    return clean(s)[0].strip()


def build_notes(b, canon, rx):
    """Chunk every note in the vault that isn't excluded in [sources].exclude."""
    excl = CFG["sources"]["exclude"]
    dt = CFG["doc_types"]
    file_people = CFG["people"]["file_people"]
    for path in sorted(VAULT.rglob("*.md")):
        rel = path.relative_to(VAULT).as_posix()        # e.g. "notes/indian-dance/Kathak.md"
        if match_any(rel, excl):
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        fm, tags, body = parse_frontmatter(raw)
        if words(body) < 10:                             # skip empty stubs
            continue
        title = note_title(rel)
        h1 = re.search(r"^#\s+(.+)$", body, re.M)
        if h1 and body[:h1.start()].strip() == "":       # a leading "# Title" overrides the file name
            title = h1.group(1).strip()
            body = body[h1.end():]
        # doc_type lets the app/eval tell kinds of text apart (person notes, step lists, references…)
        if rel in dt["person_files"]:
            doc_type = "person"
        elif rel in dt["step_list_files"]:
            doc_type = "step_list"
        elif rel in dt["reference_files"] or rel in dt["table_row_files"]:
            doc_type = "reference"
        else:
            doc_type = "topic" if tags else "journal"
        person = title if doc_type == "person" else file_people.get(rel, "")
        base = dict(source_file=rel, title=title, doc_type=doc_type,
                    source_kind="curated_note" if tags else "raw_note",
                    tags=",".join(tags), person_name=person, updated=updated_for(rel, fm))
        ntopics = note_topics(rel, tags)
        row_mode = rel in dt["table_row_files"]          # Notable Pioneers: one chunk per table row

        for sec, text in section_chunks(body):
            if row_mode and table_rows(text):
                # emit each table row as its own chunk ("Name: Katherine Dunham; Contribution: ..."),
                # so a question about one pioneer retrieves exactly that row
                for header, cells in table_rows(text):
                    name = strip_md(cells[0])
                    if not name or name.lower() == header[0].lower():
                        continue
                    row = "; ".join(f"{strip_md(h)}: {strip_md(c)}" for h, c in zip(header, cells) if c)
                    is_person = "compan" not in sec.lower()
                    txt, links = clean(row)
                    hdr = f"{title} > {sec}" if sec else title
                    b.add(f"{slug(Path(rel).stem)}__{slug(sec)}__{slug(name, 40)}", hdr, txt,
                          {**base, "section": sec, "doc_type": "pioneer_row",
                           "person_name": canon.get(name, name) if is_person else "",
                           "people": ",".join(find_people(hdr + " " + txt, canon, rx)),
                           "links": ",".join(dict.fromkeys(links))},
                          ntopics + heading_topics(sec))
                # keep the non-table text of the section as a normal chunk
                text = "\n".join(l for l in text.splitlines() if not l.strip().startswith("|"))
            if words(clean(text)[0]) < 5:
                continue
            for raw_piece in pack(text) if words(text) > MAX_W else [text]:
                piece, links = clean(raw_piece)
                if not piece:
                    continue
                hdr = f"{title} > {sec}" if sec else title
                found = find_people(hdr + "\n" + piece, canon, rx)
                if person and person not in found:
                    found.insert(0, person)
                b.add(f"{slug(Path(rel).stem)}__{slug(sec) if sec else 'intro'}", hdr, piece,
                      {**base, "section": sec, "people": ",".join(found),
                       "links": ",".join(dict.fromkeys(links))},
                      ntopics + heading_topics(sec))


def add_external(b, canon, rx, key, title, header, text, url, topics, region="", source_file="wikipedia"):
    """Add text that isn't a note (a Wikipedia abstract, a Word document) as reference chunks."""
    text = text.strip()
    for piece in pack(text) if words(text) > MAX_W else [text]:
        b.add(f"wiki__{slug(key)}" if source_file in ("wikipedia", "indian_dances.json") else f"ext__{slug(key)}",
              header, piece,
              dict(source_file=source_file, title=title, doc_type="reference", source_kind="external",
                   tags="wikipedia" if "wikipedia" in url else "external", url=url, region=region,
                   people=",".join(find_people(header + "\n" + piece, canon, rx)),
                   updated=date.today().isoformat()),
              topics)


def build_external(b, canon, rx):
    """Everything that isn't a note: Wikipedia abstracts, Indian dance list, Word docs, manual records."""
    src = CFG["sources"]
    seen = {}   # url -> (title, abstract, topics, region); dedupes pages that appear in two sources

    # 1. Wikipedia lead sections fetched by fetch_wikipedia.py (titles listed per topic in the config)
    cache = VAULT / src["wikipedia_cache"]
    if cache.exists():
        for q, e in json.loads(cache.read_text()).items():
            if e.get("status") == "ok":
                seen[e["url"]] = (e["title"], e["abstract"], set(e["topics"]), "")

    # 2. the Indian dances list (Wikipedia abstracts per dance, with region)
    dances = VAULT / src["indian_dances"]
    if dances.exists():
        for d in json.loads(dances.read_text())["dances"]:
            if not d.get("abstract") or not d.get("url"):
                continue
            url = d["url"]
            if url in seen:
                seen[url][2].add("indian")
                seen[url] = (*seen[url][:3], d.get("list_description") or "")
            else:
                seen[url] = (d.get("resolved_article") or d["name"], d["abstract"], {"indian"},
                             d.get("list_description") or "")
    for url, (title, abstract, topics, region) in seen.items():
        header = f"{title} (Wikipedia)" + (f" — {region}" if region else "")
        add_external(b, canon, rx, title, title, header, abstract, url, topics, region)

    # 3. Word documents listed in [sources].word_docs (converted with macOS `textutil`)
    for doc in src.get("word_docs", []):
        p = VAULT / doc
        if not p.exists():
            continue
        try:
            txt = subprocess.run(["textutil", "-convert", "txt", "-stdout", str(p)],
                                 capture_output=True, text=True, check=True).stdout
        except (OSError, subprocess.CalledProcessError) as e:
            print(f"  skipped {doc}: {e}", file=sys.stderr)
            continue
        txt = re.sub(r"<[^>]{1,40}>", "", txt)  # textutil leaves <TITLE>-style tags
        title = Path(doc).stem
        add_external(b, canon, rx, title, title, title, txt, "", note_topics(doc, []), source_file=doc)

    # 4. hand-written records: one JSON object per line in _rag/manual/*.jsonl
    #    (quotes.jsonl, external_links.jsonl, people_profiles.jsonl …). Only "text" is required.
    for f in sorted((VAULT / src["manual_dir"]).glob("*.jsonl")):
        for n, line in enumerate(f.read_text().splitlines(), 1):
            if not line.strip():
                continue
            r = json.loads(line)
            text = r["text"].strip()
            title = r.get("title") or f.stem
            people = r.get("people", [])
            people = people.split(",") if isinstance(people, str) else people
            doc_type = r.get("doc_type", "quote")
            kind = "external" if r.get("url") else "manual"
            for piece in pack(text) if words(text) > MAX_W else [text]:
                found = list(dict.fromkeys([p.strip() for p in people if p.strip()] +
                                           find_people(piece, canon, rx)))
                b.add(f"manual__{slug(f.stem)}__{slug(r.get('id') or title)}", title, piece,
                      dict(source_file=r.get("source_file") or f"{src['manual_dir']}/{f.name}",
                           title=title, section=r.get("section", ""), doc_type=doc_type,
                           source_kind=kind, tags=",".join(r.get("tags", [])),
                           person_name=r.get("person_name", people[0] if doc_type == "quote" and people else ""),
                           people=",".join(found), url=r.get("url", ""),
                           updated=r.get("updated", date.today().isoformat())),
                      r.get("topics", []))


# ------------------------------------------------------------------ main
def validate(records):
    """Fail loudly on anything ChromaDB would reject or that would make filters inconsistent."""
    ids = [r["id"] for r in records]
    assert len(ids) == len(set(ids)), "duplicate ids"
    keys = None
    for r in records:
        assert r["document"].strip(), r["id"]
        for k, v in r["metadata"].items():
            assert isinstance(v, (str, int, float, bool)) and v is not None, (r["id"], k, v)
        ks = set(r["metadata"])
        keys = keys or ks
        assert ks == keys, (r["id"], ks ^ keys)


def main():
    # collect names from pioneer tables first so people detection knows them
    table_names = []
    for f in CFG["doc_types"]["table_row_files"]:
        p = VAULT / f
        if p.exists():
            for sec, text in section_chunks(parse_frontmatter(p.read_text())[2]):
                if "compan" in sec.lower():
                    continue
                for _, cells in table_rows(text):
                    name = re.sub(r"\(.*?\)", "", strip_md(cells[0])).strip()
                    for n in re.split(r"\s*/\s*", name):
                        if n and n.lower() != "name":
                            table_names.append(n)
    canon, rx = build_people(table_names)

    b = Builder()
    build_notes(b, canon, rx)        # notes/ → chunks
    build_external(b, canon, rx)     # Wikipedia, manual records … → chunks
    validate(b.records)

    out = VAULT / CFG["build"]["output"]
    with out.open("w", encoding="utf-8") as fh:
        for r in b.records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # a short report so you can spot problems (e.g. a topic with 0 chunks, giant chunks)
    from collections import Counter
    m = [r["metadata"] for r in b.records]
    print(f"{len(b.records)} chunks -> {out.relative_to(VAULT)}")
    print("doc_type   :", dict(Counter(x["doc_type"] for x in m)))
    print("source_kind:", dict(Counter(x["source_kind"] for x in m)))
    print("topics     :", {t: sum(x[f"topic_{t}"] for x in m) for t in TOPICS},
          "| general:", sum(x["primary_topic"] == "general" for x in m))
    wc = sorted(x["word_count"] for x in m)
    print(f"words/chunk: min {wc[0]}, median {wc[len(wc)//2]}, max {wc[-1]}")


if __name__ == "__main__":
    main()
