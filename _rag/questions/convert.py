#!/usr/bin/env python3
"""Convert seed questions between the editable Markdown file and JSONL.

    python3 _rag/questions/convert.py to-jsonl   # seed_questions.md   -> seed_questions.jsonl  (run after editing)
    python3 _rag/questions/convert.py to-md      # seed_questions.jsonl -> seed_questions.md   (overwrites the .md!)

seed_questions.md is the file you edit. Each record looks like:

    ## q001

    **Question:** What was waacking originally called?

    | field | value |
    |---|---|
    | type | factual |
    ...

    ### Answer

    <your reference answer, any number of lines>

    ### Key points

    - <fact 1>
    - <fact 2>

    ---
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
MD = HERE / "seed_questions.md"
JSONL = HERE / "seed_questions.jsonl"

# Why two files? seed_questions.md is pleasant to read and edit by hand; seed_questions.jsonl
# (one JSON object per line) is what scripts read, e.g. evaluate.py. This script converts between
# them, so always edit the .md and then run `to-jsonl`.

# Markdown table label -> (JSON key, kind). "kind" says how to read the cell: plain string,
# yes/no boolean, or a comma-separated list of `backticked` values.
FIELDS = [
    ("type", "question_type", "str"),
    ("difficulty", "difficulty", "str"),
    ("answerable", "answerable", "bool"),
    ("status", "status", "str"),
    ("topics", "topics", "list"),
    ("chunks", "source_chunk_ids", "list"),
    ("files", "source_files", "list"),
]
KEY_ORDER = ["id", "question", "question_type", "difficulty", "answerable", "topics",
             "source_chunk_ids", "source_files", "reference_answer", "key_points", "status"]

HEADER = """# Seed questions

Edit this file, then run `python3 _rag/questions/convert.py to-jsonl` to rebuild `seed_questions.jsonl`.
See [FORMAT.md](FORMAT.md) for question types and how a good answer looks.

- Write the reference answer under **### Answer** (any number of lines, cite as [1], [2]).
- List 2–5 must-have facts under **### Key points**, one `- ` bullet each.
- Set `status` to `draft`, `approved` or `rejected`. List fields are comma-separated; `answerable` is yes/no.
- Records are separated by a line containing only `---`.

"""


def fmt_val(v, kind):
    if kind == "bool":
        return "yes" if v else "no"
    if kind == "list":
        return ", ".join(f"`{x}`" for x in v)
    return str(v)


def parse_val(s, kind):
    s = s.strip()
    if kind == "bool":
        return s.lower() in ("yes", "true", "y", "1")
    if kind == "list":
        return [x.strip().strip("`").strip() for x in s.split(",") if x.strip().strip("`").strip()]
    return s


def to_md():
    recs = [json.loads(l) for l in JSONL.open(encoding="utf-8") if l.strip()]
    out = [HEADER]
    for r in recs:
        out.append(f"## {r['id']}\n\n**Question:** {r['question']}\n\n| field | value |\n|---|---|")
        for label, key, kind in FIELDS:
            out.append(f"| {label} | {fmt_val(r.get(key, [] if kind == 'list' else ''), kind)} |")
        out.append("\n### Answer\n")
        out.append(r.get("reference_answer", "").strip())
        out.append("\n### Key points\n")
        kps = r.get("key_points") or []
        out.append("\n".join(f"- {k}" for k in kps) if kps else "- ")
        out.append("\n---\n")
    MD.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {len(recs)} records -> {MD}")


def parse_block(block):
    m = re.search(r"^## (\S+)", block, re.M)
    if not m:
        return None
    r = {"id": m.group(1)}
    q = re.search(r"^\*\*Question:\*\*\s*(.+)$", block, re.M)
    r["question"] = q.group(1).strip() if q else ""
    labels = {label: (key, kind) for label, key, kind in FIELDS}
    for row in re.finditer(r"^\|\s*([^|]+?)\s*\|\s*(.*?)\s*\|\s*$", block, re.M):
        label, val = row.group(1), row.group(2)
        if label in labels:
            key, kind = labels[label]
            r[key] = parse_val(val, kind)
    ans = re.search(r"^### Answer\s*\n(.*?)(?=^### Key points|\Z)", block, re.M | re.S)
    r["reference_answer"] = ans.group(1).strip() if ans else ""
    kp = re.search(r"^### Key points\s*\n(.*)", block, re.M | re.S)
    kps = []
    if kp:
        for line in kp.group(1).splitlines():
            line = line.strip()
            if line.startswith(("- ", "* ")) and line[2:].strip():
                kps.append(line[2:].strip())
    if kps:
        r["key_points"] = kps
    return {k: r[k] for k in KEY_ORDER if k in r}


def to_jsonl():
    text = MD.read_text(encoding="utf-8")
    blocks = re.split(r"^---\s*$", text, flags=re.M)
    recs = [r for r in (parse_block(b) for b in blocks) if r]
    ids = [r["id"] for r in recs]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        sys.exit(f"duplicate ids: {sorted(dupes)}")
    with JSONL.open("w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(recs)} records -> {JSONL}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "to-md":
        to_md()
    elif cmd == "to-jsonl":
        to_jsonl()
    else:
        sys.exit(__doc__)
