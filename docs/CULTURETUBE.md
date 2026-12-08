# CultureTube and MovementRAG

[CultureTube](https://culturetube.org/) (source in `~/Documents/GitHub/CultureTube`) is a hand-tended library of 6,723 YouTube videos on movement, music, arts, culture and the body. Videos are sorted into section → subcategory → topic and tagged as documentary, performance, tutorial, lecture or history. MovementRAG is the *reading* side of the same subject: notes that explain styles, history and technique. Used together, the chat can explain something and then show it.

## What's wired in now

1. **Videos are a second ChromaDB collection.** `python3 _rag/load_chroma.py` reads `data/videos.json` from the CultureTube repo (path in `[culturetube].videos`). It stores one record per video, embedded as `title | topic | subcategory | category | type | channel`. Videos live in their own `culturetube` collection, not in the notes collection, so short video titles never push note chunks out of the model's context.
2. **Every chat answer gets "Watch on CultureTube".** After retrieving note chunks, `rag.recommend_videos()` searches the video collection with the question plus the titles of the top two sources. For "who renamed punking?", the top sources are the waacking notes, so the videos are waacking histories. It drops weak matches (`max_distance`), slightly prefers your curated picks, and shows 3 videos. Each one has a YouTube link, the channel, its length, and a link to that topic's page on CultureTube (for example `https://culturetube.org/#c=Dance&s=Street+%26+Club&t=Waacking`).
3. **Switchable.** Users can turn recommendations off in the chat's Options panel, set `[culturetube].k = 0` to disable them, or point `site_url` at `http://localhost:8765/` while developing the site.

Example, tested on 2026-12-01:

| Question | Recommended videos (topic) |
|---|---|
| Who renamed punking to waacking? | *WHAT IS WAACKING? LGBTQ History of Punking, Whacking, Waacking* (Kumari Suraj), *Waacking: used or abused? Documentary*, *The History of Waacking* (Waacking) |
| What is the ginga in capoeira? | *Capoeira Tutorial Basics: Ginga*, *Capoeira – A journey to the roots of this Afro-Brazilian martial art* (Capoeira) |
| How do I practise house footwork? | *House Dance Tutorial – Happy Feet Progression*, *Scribble foot*, *Knee Support Exercises for House Dancers* (House dance) |

## Can CultureTube videos be citations?

**As recommendations, yes, and that's what is built. As numbered evidence for claims, not yet.**

A citation `[3]` promises that source 3 says what the sentence claims. Right now the catalog has only a title, channel, topic and type for each video. If those went into the model's numbered sources, Qwen3 could cite "[3] *The History of Waacking*" for facts the title doesn't contain, which makes it a hallucination with a citation attached. So videos appear in a separate "Watch on CultureTube" block, not in the numbered source list.

To make videos properly citable:

1. **Add descriptions and transcripts.** CultureTube's roadmap already plans to enrich metadata with `yt-dlp -J`. Fetch auto-captions too (`yt-dlp --write-auto-subs --skip-download`), starting with the ~1,000 curated videos.
2. **Chunk transcripts like notes.** Split them into ~250-word pieces with start times and load them as a third collection (`culturetube_transcripts`). Each chunk's header is `Video title > 03:12–05:40`.
3. **Cite with timestamps.** Send transcript chunks to the model with labels like `[V1]`. The answer can then say "Jeffery Daniel brought it to Soul Train [V1]", and the link opens `https://www.youtube.com/watch?v=…&t=192s`.
4. **Evaluate it.** Add 10–15 questions whose gold chunks are transcript pieces, so `evaluate.py` measures them like everything else.

## How CultureTube itself can improve with MovementRAG

| Idea | What changes | Effort |
|---|---|---|
| **Open a specific video from a link** | Add a `v=<videoId>` parameter to the URL hash in `site/app.js`. `readHash()` reads it and calls `openVideo(id)`. The chat can then link to the video *inside* CultureTube instead of sending people to YouTube. | ~10 lines |
| **"About this style" on every topic page** | Generate a 3–4 sentence summary per topic from the MovementRAG notes, with Qwen3 and citations, and show it above the video grid. You review each one once, then it ships as static text. | Medium |
| **Ask from the site** | Embed the Gradio chat as a side panel (`<gradio-app src="https://chat.culturetube.org">` or an iframe) and pass the current topic, so questions on the Waacking page default to the waacking topic filter. | Medium |
| **Static topic pages for search engines** | The roadmap lists pre-rendering pages per topic for SEO. Those pages can carry the "About this style" text and links to the notes, which makes them useful pages rather than empty shells. | Medium |
| **One shared taxonomy** | Map CultureTube topics to MovementRAG topics (*Waacking* → `waacking`, *Kathak* → `indian`, and so on). Recommendations can then be limited to the answer's topic, and the site can show "Read about this" links. | Small |
| **Seed new topics from the notes** | The notes name hundreds of styles, artists and folk forms (*Indian Folk Dances*, *Dance Styles of the World*, *Notable Pioneers and Companies*). Missing ones become new CultureTube topics, which is already on its roadmap. | Small to medium |
| **Learning paths** | Turn an answer into a short ordered playlist: one documentary or history, then a tutorial, then a performance, using the type tags the catalog already has. | Small |
| **"Why watch" notes** | For the best ~300 videos (roadmap Phase 1), draft a one-line note from MovementRAG facts, then edit it yourself. | Medium |
| **Feedback loop** | The chat's like/dislike buttons save to `_rag/feedback/`. Disliked answers or videos point to missing notes, weak videos to drop, or training pairs for DPO. | Already built |

## Settings (`_rag/rag_config.toml`)

```toml
[culturetube]
videos       = "../GitHub/CultureTube/data/videos.json"   # relative to the vault, or absolute
site_url     = "https://culturetube.org/"                 # http://localhost:8765/ for local testing
collection   = "culturetube"
k            = 3                                          # 0 turns recommendations off
max_distance = 0.6
```

After rebuilding the CultureTube catalog, refresh the collection with `python3 _rag/load_chroma.py --only videos`.
