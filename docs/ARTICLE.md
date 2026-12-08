# Teaching Machines Why We Move

### MovementRAG and the case for a cultural language model of music, dance and theatre

*Draft article for a talk. December 2026.*

---

## 1. A question no model answers well

Ask a general chatbot what the *ginga* is in capoeira, or why a Kathak dancer's spins end on the *sam* (the first beat of the rhythmic cycle), and you get a fluent answer that is often vague, sometimes wrong, and almost never sourced. Ask a dance-generation model to "dance this like Odissi," and it can't, because it has never seen Odissi.

That isn't because the knowledge doesn't exist. It exists in teachers, studios, archives, festival programmes, notation systems and millions of hours of video. It just hasn't been gathered into a form machines can learn from.

This talk is about that gap: why it exists, why it matters beyond the arts, and a first small step I built to start closing it, a system called **MovementRAG**.

---

## 2. The data problem: lots of video, very few labels

Data is the first obstacle, and it's worse than I expected.

Dance video is everywhere. But **video isn't data until someone labels it**. To use dance in language-model systems, a recording needs annotations: what the movement is, which tradition it belongs to, how it relates to the music, and ideally *why* it is done. Here is roughly what exists:

- **AIST++**, the standard benchmark used by most dance-generation papers, has 1,408 sequences, about 5 hours, all from **10 street-dance genres**.
- **FineDance** (ICCV 2023) has about 14.6 hours across 22 genres. Like AIST++, it has motion and music but **no text**.
- **Text-annotated dance** is very recent. **MDD** (ICCV 2025) has about 10 hours of duet motion capture with 10,000+ text descriptions. **OpenDanceSet** (2025) reports 100+ hours from internet video with expert text annotations.
- Researchers still describe music + dance + text triplets as scarce. **TeMuDance** (2026) builds *pseudo*-triplets by stitching separate datasets together because real ones are rare.
- **Non-Western classical forms** have small, single-purpose datasets: a few thousand hand-gesture (*mudra*) images for Kathak or Bharatanatyam, and a Kinect-recorded set of Bharatanatyam *adavus* (basic step units) from IIT Kharagpur.

What almost nothing captures is **meaning**: the story a gesture tells, the character being played, the ritual context, the intent behind a movement. The labels that exist describe **what** the body does, rarely **why**.

Compare that with finance. **BloombergGPT** trained on **363 billion tokens** of curated financial text, gathered over four decades by a company whose business is data. Dance has nothing like that, and theatre has even less.

> **Takeaway:** the bottleneck for AI in embodied culture is not model architecture. It is curated, labelled, meaningful data.

---

## 3. What the research shows

Five pieces of recent work show what is possible, each from a different angle.

### BloombergGPT: domain models work when someone invests in the data

Bloomberg built a 50-billion-parameter model on roughly half curated financial text and half general web text. It beat comparable models on financial tasks without losing general ability. The authors credit three things for the result, in order: **the curated dataset first**, the tokenizer second and the architecture third. They also built their own internal evaluations, because public benchmarks didn't match how the model would actually be used.

The lesson is that **a domain gets good AI when it gets curated data, its own evaluation, and funding.** Finance had all three. Culture has had none.

### EDGE (Stanford): machines can generate convincing dance

EDGE produces realistic, physically plausible dance from music using a diffusion model. It can be **edited**: fix the legs and generate the arms, or fill in the movement between two poses. In a large user study, people preferred its output to earlier systems' and sometimes to real motion capture.

But the authors make two admissions that matter here. The standard automatic quality metrics **disagreed with human judges**, and dance quality is "complex, subjective, and even culturally specific." Their training data is the 10 street genres of AIST++.

### DanceChat: language is the bridge between music and movement

Music doesn't tell you which movement to do. DanceChat's fix is to have an LLM act as a **"pseudo-choreographer"** that writes text instructions ("bounces lightly to the beat, alternating shoulder pops…"), which then guide motion generation. Adding text improved realism, diversity and user preference.

The limitation they state is the important part: the LLMs they use are **not specialised for dance**, and they propose dance-specific language models as future work. Their choreographer knows only tempo, key and a genre label. It knows nothing about a style's history, technique or purpose.

### MuFun: music understanding in one model

MuFun replaces many single-purpose music tools (genre, key, chords, instruments, structure, lyrics) with **one** model built on Qwen3-8B, the same open model MovementRAG uses. It follows whole songs, up to 6.5 minutes. On a new 16,000-question benchmark it beats general audio models by more than 15 points. Its authors name **dance and video** as the next frontier.

### UT Austin: dance as a language with a sense of place

A dance professor (Sinclair Ogaga Emoghene) and a robotics engineer (Lillian Chin) are building a "large movement language model." They split motion-capture recordings into reusable units called **kinemes**, much as text is split into words, and tag each with geography, climate and terrain. They have recorded 155 dances from 33 countries, are aiming for 500+ from 40+, and are already finding shared timing patterns between dances in Ghana and north-eastern Nigeria. Their funder requires open release of data, code and model weights.

This is the closest work to my motivation, and it pairs a **dancer with a roboticist**.

### What's missing across all five

Put them side by side and a pattern appears:

| | Music | Movement | Story, character, intent |
|---|---|---|---|
| Models that exist | MuFun, Jukebox | EDGE, DanceChat, kinemes | **none** |
| What connects them | **text** | **text** | **text** |

Every system passes information through **language**. None of them models **why**: the narrative, the character, the cultural intent. That is the domain of theatre and of cultural knowledge, and it is the missing layer.

---

## 4. Music, dance and theatre are one domain

Academia and industry treat music, dance and drama as separate fields with separate datasets. Most of the world's performance traditions never separated them.

- India's national academy for the performing arts, the **Sangeet Natak Akademi**, is literally the academy of *music, dance and drama*, one institution.
- **Kathak** comes from the *kathakars*, storytellers. Footwork, rhythm and narrative are one practice.
- **Abhinaya**, the expressive side of Indian classical dance, is acting done through the body, timed to music.
- **Capoeira** can't be understood without its music (the berimbau and its songs), its movement, and the ritual of the *roda*.
- **Butoh, physical theatre and cabaret** deliberately blur the line between dancer and actor.
- In film, games and visual media, choreography, score and character are designed together.

So the useful unit of knowledge isn't "dance." It is **embodied cultural performance**: something heard, moved and meant at the same time. An AI system for this domain should be a **cultural-studies language model** that understands all three together, not three separate tools.

---

## 5. Who this is for

**Dancers.** Grounded answers about technique, history and style, with sources and example videos. Help connecting a movement to the music, and finding where it came from.

**Musicians.** The other side of the link: how rhythm cycles, phrasing and tempo shape movement in different traditions. Help composing *for* bodies.

**Theatre and visual media.** Character work, physical storytelling, mask and gesture traditions. Previsualising scenes. Culturally accurate movement for animation, film and games, instead of every character dancing the same street styles.

**Researchers in movement anthropology.** A searchable, cited knowledge base that crosses traditions and can be compared with motion data, like UT Austin's Ghana–Nigeria finding.

---

## 6. Why robotics should care: intent

This part ties to my own interests: movement anthropology, alignment, and how humanoid robots move.

Robotics has made huge progress on **how** to move: balance, joint control, imitating motion capture. Humanoid robots can now dance, flip and walk on rough ground. What they mostly lack is **why**: the intent behind a movement.

**Intent is a black box in two directions.**

1. **For robots learning from humans.** A demonstration shows the trajectory but not the purpose. Was the arm raised to greet, to threaten, to balance, or to mark the beat? Copy the trajectory without the intent and the robot moves correctly but means the wrong thing, or nothing.
2. **For humans reading robots.** People constantly read intent from movement. A robot whose movements carry no readable intent is unsettling at best and unsafe at worst.

Movement traditions are thousands of years of carefully studied **intent encoded in movement**. Dance pedagogy explains why a movement starts from the core, where the breath goes, how weight shifts before a turn, and what a gesture means to an audience. That is exactly the information a trajectory leaves out.

**Where a cultural movement model could help:**

- **Biomechanics ideation.** Dance and martial-arts techniques are refined solutions to physical problems: efficient spinning, safe landings, balance on small supports, how momentum moves through the body's structure. Written technique knowledge can suggest hypotheses and control strategies to test on humanoid structures, not just motions to copy.
- **Better imitation.** Pair motion data with an explanation of *what the movement is for*, so a robot can adapt it (shorter limbs, different weight, a different task) without losing its purpose.
- **Alignment.** Making a robot's movement match human intent and expectations *is* an alignment problem, in the body. Grounded cultural knowledge gives a vocabulary for it: what a movement means, in which context, to whom.
- **Cultural fit and respect.** Greetings, personal space and gesture meanings differ across cultures. Some movements are sacred or restricted. A robot that knows this behaves better.

EDGE already provides the right tools on the motion side: joint-wise editing (keep the robot's legs stable, generate the arms) and physical-plausibility checks. What's missing is the layer that says what the movement should *mean*.

---

## 7. What I built: MovementRAG

**MovementRAG** is a question-answering assistant for dance and movement knowledge. It runs entirely on open-weights models.

**How it works:**
- A curated knowledge base of **82 hand-written notes** in 15 topic folders: styles, history, technique, theory and anthropology, the body, choreography, musicality, performance and storytelling, teaching. Plus Wikipedia summaries and **175 profiles** of people and organisations, giving **1,595 searchable chunks**.
- **Retrieval-augmented generation (RAG):** for each question, the system finds the 6 most relevant passages, and **Qwen3-8B** answers from them with **numbered citations**. It is instructed to say so when the notes don't cover something instead of guessing; the evaluation below shows it doesn't always manage this yet.
- **Video recommendations** from a catalogue of **6,723 CultureTube videos**.
- A **four-layer evaluation**: retrieval, citations, an LLM judge, and human calibration. It runs on **100 approved questions** with reference answers. Retrieval: the right source is in the top 6 for every answerable question (hit@6 = 1.00, recall@6 = 0.97).
- Runs on a Mac (Ollama), on NYU's HPC cluster (vLLM on GPUs), or as a web chat. For the demo, the chat runs on my Mac and is shared through a temporary public link.
- The videos open inside **CultureTube** (culturetube.netlify.app), the companion video library I built: 6,723 hand-filtered videos sorted by section, style and type, so an answer can explain a movement and then show it.

### Does retrieval actually help?

I ran all 100 questions twice on an A100 at NYU: once with the notes (RAG) and once without them (closed book), using the same model.

| | closed book | RAG |
|---|---|---|
| Key points of the reference answer covered | 25% | **79%** |
| Claims supported by the notes | 45% | **95%** |
| Correct behaviour (answer, or decline when the notes don't cover it) | 28% | **59%** |
| Citations pointing to a real source | — | **100%** |

All three improvements are well outside their 95% confidence intervals, and the RAG answers come back faster.

The evaluation also shows where it fails, and that matters as much. When a question is *outside* the notes, the model too often answers anyway from loosely related sources instead of saying "the notes don't cover this". Asked about *Alarippu* in Bharatanatyam, which the notes don't describe, it gave a fluent, cited and unsupported answer. In cultural knowledge, a confident wrong answer with a citation is the most harmful failure, so fixing it comes first. The grades are also provisional: the model graded its own answers, and a human check of 20 answers is the next step.

**Why RAG instead of training a model?** It is the low-budget version of BloombergGPT's lesson. I can't pretrain a 50-billion-parameter model, but I *can* curate the data and put it into an open model when each question is answered. Every answer can be traced to a source, and attribution matters a great deal in cultural knowledge.

### What I cut, and why

My original goal was a **multimodal** system that would understand music audio, watch dance video, and possibly generate movement with diffusion models like EDGE. I cut the scope to **text plus YouTube video recommendations**, for two reasons:

1. **Data cleaning.** As section 2 shows, the labelled data doesn't exist in usable form for most traditions. Building it means collecting, cleaning, segmenting and annotating video. That is a project in itself.
2. **Diffusion and multimodal training** need far more compute and time than one semester allowed.

So I built the part that comes first and that everything else depends on: **the knowledge layer**.

---

## 8. What comes next: a dataset and a benchmark

The work most worth doing next isn't a bigger model. It is **data and evaluation**, the two things BloombergGPT credits and EDGE shows are lacking.

**A multimodal cultural movement dataset.** Each clip would be annotated across music, movement and meaning:

| Layer | Example annotations |
|---|---|
| Movement | body parts, step or posture names, effort qualities (e.g. Laban: weight, time, space, flow), *what* the body does |
| Music | tempo, rhythmic cycle (tala, clave), where the movement lands relative to the beat or cycle |
| Meaning and intent | character, emotion, narrative, function (ritual, social, competitive, theatrical), *why* the movement is done |
| Context | tradition, region, lineage or teacher, setting, any restrictions on use |
| Consent | performer and community consent, licence, attribution |

**A benchmark for cultural movement understanding**, in tiers:

1. **Knowledge:** factual questions with sources (MovementRAG's current 100 questions, extended).
2. **Music ↔ movement:** "where does this step land in the cycle?" "which tradition does this rhythm suggest?"
3. **Intent:** "why is this gesture performed here?" "what character is being portrayed?" This is the tier nothing measures today.
4. **Cross-tradition comparison:** similarities and differences, as in UT Austin's Ghana–Nigeria example.
5. **Context and safety:** recognising when a movement is ceremonial, restricted, or needs attribution.

MuFun's benchmark suggests a practical format: turn labelled data into **multiple-choice questions**, which are cheap to grade and easy to scale. EDGE's lesson is to **keep human experts in the loop**, because automatic metrics miss what matters in dance.

**The longer arc:**

```
  today                    next                      later
  ─────                    ────                      ─────
  text knowledge     →     + music understanding  →  + movement generation
  (MovementRAG)            + video / motion            + avatars and
                             retrieval                   humanoid robots
                           + dataset & benchmark       (grounded in intent)
```

---

## 9. Closing

BloombergGPT proved that a domain gets powerful AI when someone invests in its data. EDGE and DanceChat proved that machines can generate movement. MuFun proved that music can be understood in one model. UT Austin is showing that movement can be read like a language.

What's still missing is the layer that understands **why** we move: the music we move to, the story we tell, the culture we carry. Dance, music and theatre hold that knowledge together, and it matters for artists, for researchers, and for the robots that will increasingly share our spaces.

MovementRAG is a small first step: a cited, open, text-based knowledge layer for movement. The next steps are the data and benchmarks that would let this become multimodal, and eventually let machines move with intent and not only with accuracy.

---

## Appendix A: Suggested slides and speaker notes

*About 13 slides, 12–15 minutes. Each slide maps to a section above. The speech lines are short talking points to say in your own words.*

| # | Slide title | On the slide | What to say |
|---|---|---|---|
| 1 | **Teaching Machines Why We Move** | Title, your name, one striking image of performance | "This talk is about the gap between how machines move and why humans move." |
| 2 | A question no model answers well | The ginga / Kathak sam example; "fluent, vague, unsourced" | The knowledge exists in people and video, not in a form machines can learn from. |
| 3 | Lots of video, very few labels | AIST++ 5 h / 10 street genres · FineDance ~14.6 h, no text · MDD & OpenDanceSet (2025) first text-labelled sets · vs. BloombergGPT: 363B tokens | The labels that exist describe *what*, rarely *why*. Data is the bottleneck. |
| 4 | BloombergGPT: data + evaluation + funding | 50B model; half curated finance data; "data first, tokenizer second, architecture third" | Finance had all three ingredients; culture has had none. |
| 5 | Machines can generate dance | EDGE + DanceChat: diffusion, editing, LLM as "pseudo-choreographer" | Generation works, but metrics fail and the LLM doesn't know dance. Both authors say so. |
| 6 | Music and movement as language | MuFun (one music model, Qwen3-8B) · UT Austin kinemes + place metadata | Everyone is converging on *text* as the bridge. |
| 7 | The missing layer | The table: music / movement / **intent = none** | Nobody models *why*. That's theatre and culture. |
| 8 | One domain: music, dance, theatre | Sangeet Natak Akademi, Kathak storytellers, abhinaya, capoeira roda | Most of the world never separated them, so our AI shouldn't either. |
| 9 | Who it's for | Dancers · musicians · theatre & visual media · anthropologists | Concrete use for each group. |
| 10 | Robotics: intent is the black box | How vs. why; the two directions; biomechanics, imitation, alignment, cultural fit | Movement traditions are centuries of intent encoded in movement. |
| 11 | What I built: MovementRAG | Pipeline diagram; 82 notes → 1,595 chunks; Qwen3-8B; citations; 6,723 CultureTube videos; RAG vs closed book: key points 25% → 79%, supported claims 45% → 95% | Live demo of a cited answer, then click a video into CultureTube. RAG is "BloombergGPT on a student budget." Say honestly that it still answers some questions it should decline. |
| 12 | What I cut, and what's next | Multimodal + diffusion cut (data cleaning, compute) → dataset schema + 5-tier benchmark | The next contribution is data and evaluation, not a bigger model. |
| 13 | Closing | "Machines that move with intent, not only accuracy" | Restate: the missing layer is why we move. Thank you and questions. |

**Tips:** Slide 3 is your strongest motivation slide, so give it time. Slide 11 lands best with a live question to the chatbot, e.g. "What is the ginga in capoeira?", showing the citations and video picks. Start `./deploy/share.sh` on the Mac before the talk (the link changes on every start), keep the Mac awake and plugged in, and have a screenshot ready in case the network fails. The demo runs the 4-bit Ollama version of Qwen3-8B, while the numbers on the slide come from the full-precision model, so answers may differ slightly.

---

## Appendix B: Sources

**Papers and articles discussed**
1. Wu et al. (2023). *BloombergGPT: A Large Language Model for Finance.* arXiv:2303.17564.
2. Wang et al. (2025). *DanceChat: Large Language Model-Guided Music-to-Dance Generation.* arXiv:2506.10574.
3. UT Austin College of Fine Arts (Oct 2026). *Dance and engineering professors team up to build an AI model that can read dance movement.* https://finearts.utexas.edu/news/dance-engineering-professors-team-build-ai-model-can-read-dance-movement
4. Tseng, Castellon & Liu (2023). *EDGE: Editable Dance Generation From Music.* CVPR. arXiv:2211.10658.
5. Jiang et al. (2025). *Advancing the Foundation Model for Music Understanding* (MuFun). arXiv:2508.01178.

**Dataset landscape (section 2)**
- Li et al. (2021). *AI Choreographer* (AIST++). ICCV.
- Li et al. (2023). *FineDance: A Fine-grained Choreography Dataset for 3D Full Body Dance Generation.* ICCV. https://arxiv.org/abs/2212.03741
- Gupta et al. (2025). *MDD: A Dataset for Text-and-Music Conditioned Duet Dance Generation.* ICCV. https://arxiv.org/abs/2508.16911
- *OpenDance: Multimodal Controllable 3D Dance Generation with Large-scale Internet Data* (2025). https://arxiv.org/abs/2506.07565
- *TeMuDance: Contrastive Alignment-Based Textual Control for Music-Driven Dance Generation* (2026). https://arxiv.org/abs/2604.17005
- IIT Kharagpur, Bharatanatyam Adavu video data. https://cse.iitkgp.ac.in/resgrp/hci/Video%20Data.html
- Kathak Hand Gestures Dataset (Mendeley Data). https://data.mendeley.com/datasets/pr5t257td4

*Note: dataset sizes are as reported in the papers and search results. FineDance is cited as both 14.6 h / 22 genres (original paper) and 7.7 h / 16 genres (some later papers). Check the version you cite before presenting.*
