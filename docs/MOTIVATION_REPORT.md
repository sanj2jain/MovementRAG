# Why MovementRAG: from domain language models to embodied culture

*A literature-grounded motivation report. December 2026.*

This report uses five sources to explain why a movement-knowledge RAG system is a sensible first step, and where such a system can lead: robotics, education, health and cultural preservation. Its central argument is that **music, dance and drama are one domain of culture, not three**, and that today's AI research treats them as separate silos. MovementRAG can be the shared knowledge layer between them.

| # | Source | What it is | The lesson for MovementRAG |
|---|---|---|---|
| 1 | **BloombergGPT** (Wu et al., Bloomberg, 2023) | A 50B-parameter LLM for finance | Curated domain data beats scale; a domain needs its own evaluation |
| 2 | **DanceChat** (Wang et al., Queen Mary University of London, 2025) | An LLM acts as a "pseudo-choreographer" for music-to-dance generation | Text is the bridge between music and movement, but generic LLMs don't know dance well |
| 3 | **UT Austin "large movement language model"** (Emoghene & Chin, announced Oct 2026) | Motion-capture dance from many countries, cut into "kinemes" and tagged with place | Movement can be treated as a language, and its cultural context must be labelled |
| 4 | **EDGE** (Tseng, Castellon & Liu, Stanford, 2022) | Editable, physically plausible dance generation with diffusion | Movement generation is ready; evaluating it is the hard part, and it is culturally specific |
| 5 | **MuFun** (Jiang et al., Zhejiang University & NetEase Cloud Music, 2025) | A single foundation model for music understanding on Qwen3-8B | Music understanding can be unified in one model, and its authors name dance as the next step |

---

## 1. Introduction: the gap

Large language models are good at text in general and weak in specialised areas. The specialised areas that got their own models first were the ones with money and machine-readable archives behind them: finance, law, medicine, code. Culture, and embodied culture in particular, has neither. A dance tradition lives in bodies, teachers, oral history, video and some notation. It does not live in a 40-year text archive.

The papers below show three separate research lines that are all moving toward the same place:

- **Domain LLMs** (BloombergGPT): a field gets better AI when someone curates its knowledge.
- **Movement generation** (EDGE, DanceChat): models can now produce realistic dance from music.
- **Music and movement understanding** (MuFun, UT Austin): models can analyse music, and movement is starting to be treated as a language.

What none of them has is a **grounded, cited and culturally aware knowledge layer**. That layer would explain what a movement *means*, where it comes from, how it relates to the music and story it belongs to, and how it should and should not be performed. MovementRAG is a first version of that layer.

---

## 2. The five sources

### 2.1 BloombergGPT: the domain-specific playbook

**What they did.** Bloomberg trained a 50-billion-parameter, BLOOM-style model on a mixed corpus. About half of it (363B tokens, 51%) was **FinPile**, financial documents Bloomberg's analysts had collected and curated over decades: web, news, filings, press releases and Bloomberg's own text. The other half (345B tokens) was general data: The Pile, C4 and Wikipedia. They trained on 569B tokens for about 53 days on 512 A100 GPUs.

**What they found.** The model beat comparable models on financial tasks by wide margins and kept up with them on general benchmarks. The authors rank the causes of that success in this order: **(1) a well-curated internal dataset, (2) the tokenizer, (3) an up-to-date architecture.** They also argue that public benchmarks don't match real use. They built internal evaluations that reflect what their users actually do, such as sentiment, named-entity recognition and turning plain English into Bloomberg Query Language.

**Openness.** They did not release the weights. Model weights can leak training text, so releasing them would in effect release FinPile, which is their business.

**What this means for MovementRAG.**

1. **Curation is the advantage, not scale.** MovementRAG's 82 hand-rewritten notes, 15 topic folders and 175 people/organisation profiles are a small FinPile for movement. No general model has that.
2. **RAG is the cheap version of BloombergGPT.** A student project cannot pretrain a 50B model. Retrieval puts curated domain knowledge into an open 8B model at inference time, and every answer stays traceable to a source. For culture, where attribution and lineage matter, that traceability is a feature.
3. **Evaluate like Bloomberg.** The 100 approved questions with gold chunk IDs and the four-layer scorecard (`_rag/evaluate.py`) play the role of Bloomberg's internal benchmarks: tests shaped by real use, not borrowed from leaderboards.
4. **The opposite position on openness.** Bloomberg keeps its data closed to protect a business. Cultural knowledge belongs to communities, so it should go the other way: open-weights models, cited sources and community control over what gets included. The UT Austin funder takes the same position (section 2.3).

### 2.2 DanceChat: language as the choreographer

**The problem it addresses.** Music gives only abstract cues (melody, groove, mood). It never says which movement to do, and one piece of music allows many valid dances. Paired music-and-motion data is also scarce, because motion capture is expensive.

**What they did.** DanceChat extracts a "music caption" (tempo, key, chord progression, beats) with standard tools. It then asks an LLM (GPT-4o) to write HumanML3D-style movement instructions, for example *"the dancer bounces lightly to the beat, alternating shoulder pops with a subtle chest pump."* Those instructions are encoded with CLIP and fused with Jukebox music features and beat features. The result conditions a diffusion model built on EDGE. A multi-modal alignment loss uses **text as the common space** between music and motion.

**What they found.** On AIST++ it had the best physical foot-contact score (PFC 0.828, versus 1.536 for EDGE) and diversity closest to the ground truth. In user studies, people preferred it over EDGE 60% of the time, and 66% of the time on unseen "in-the-wild" music. The ablation is the key result: music + beat + text beats music alone on every metric.

**The limitation they state.** They depend on general LLMs "not fully optimized for dance," and propose "custom training for language models specifically tailored for dance" as future work.

**What this means for MovementRAG.** DanceChat shows that **natural language about movement is the missing link between sound and body**, and its own limitation points to what is missing: a dance-literate language layer. Its pseudo-choreographer works from tempo, key and a genre label only. It knows nothing about the history, vocabulary, technique or intent of the style. A MovementRAG-grounded choreographer could write instructions such as "waacking arm rolls on the downbeat, with a pose on the break." Those would come from cited notes on waacking and musicality instead of the LLM's generic guesses. This is the most direct technical bridge between this project and the generation literature.

### 2.3 UT Austin: a "large movement language model" for dance

*(Source: the UT Austin College of Fine Arts news article, October 21, 2026. No technical paper is linked yet, so details are limited to what the article reports.)*

**Who.** Sinclair Ogaga Emoghene (Dance, Department of Theatre and Dance) and Lillian Chin (Electrical and Computer Engineering, a robotics researcher whose soft 3D-printed sensor pads measure force and pressure that cameras can't see). The Lab for Immersive Media provides motion capture.

**What.** They treat dance as a language. Language models split text into tokens, and this project splits motion-capture recordings into small reusable units it calls **"kinemes."** Each kineme is tagged with **geography, climate and terrain**, so the model can learn how place shapes the way bodies move. So far they have 155 recordings from 33 countries, aiming for more than 500 recordings from more than 40 countries. One early finding is a shared timing pattern in torso-and-limb coordination between Adzogbo (Ghana) and Borno (north-eastern Nigeria) dances, which may point to historical contact along trans-Saharan trade routes.

**Why it matters.** It is funded by $643,719 from Schmidt Sciences' Humanities and AI Virtual Institute, through August 2029. The grant **requires open release** of code, model weights and benchmark datasets. Emoghene's framing is that embodied movement is one of the densest forms of human knowledge, and that documenting it keeps it from disappearing as traditions change.

**What this means for MovementRAG.** This is the closest thing to MovementRAG's mission in the set, and the two are complementary:

- UT Austin builds the **movement-side** representation: kinemes from motion capture, with place metadata.
- MovementRAG builds the **knowledge-side** representation: text about styles, history, technique and meaning, with citations.

A kineme tagged "Ghana / coastal / Adzogbo" becomes useful to a person, or a robot, only when something can explain what Adzogbo is, when it is danced and what it means. That is a retrieval problem. Their release requirement means the two could actually connect later.

### 2.4 EDGE: editable, physically plausible dance

**What they did.** EDGE is a transformer-based diffusion model, conditioned on music features from **Jukebox**, a large generative music model. Dance is represented as 24-joint SMPL poses plus foot-contact labels. Because it is a diffusion model, EDGE can be **edited** at inference time with no extra training: fix some joints (upper body, lower body), fix keyframes, fill in between two motions, or chain clips into dances of any length.

**Physical realism.** EDGE adds a **Contact Consistency Loss**, which makes the model predict foot contact and stay consistent with its own predictions. It also introduces the **Physical Foot Contact (PFC)** score, which checks that the centre of mass accelerates only when a foot is planted. Working in joint-angle space guarantees fixed bone lengths. The authors note that a competing method lets bone lengths drift by up to ±20%.

**What they found.** In a study with 147 raters and 11,610 comparisons, people preferred EDGE over earlier methods by a wide margin, and at one setting even preferred it over real motion-capture dances. Jukebox features were critical for music outside the training set.

**Their warning about evaluation.** The standard automatic metrics (FID-k, FID-g) **disagreed with human judgement**. The beat-alignment metric also penalises valid choices such as dancing at half-time or deliberately skipping a beat. In their words, dance quality is "complex, subjective, and even culturally specific."

**What this means for MovementRAG.**

1. **Generation is largely solved; meaning is not.** EDGE and DanceChat can produce convincing movement. Neither can say whether it is *right* for the style, the occasion or the story.
2. **Training data is culturally narrow.** Both EDGE and DanceChat train on AIST++: 1,408 sequences of 10 *street* dance genres. Nothing in it covers Kathak, Odissi, capoeira, butoh or African traditions. MovementRAG's notes already cover these.
3. **Editability is what robotics needs.** Joint-wise constraints such as "keep the legs stable and generate only the arms" are exactly the constraints a robot works under (section 4).
4. **Evaluation needs human and cultural judgement.** This supports MovementRAG's existing choice of a human-calibration layer in the scorecard.

### 2.5 MuFun: one foundation model for music understanding

**What they did.** MuFun replaces many narrow music-information-retrieval models with **one** model. It joins a Whisper-large-v3 audio encoder, using features fused from four layers for both low-level timbre and high-level structure, to a **Qwen3-8B** language model through a small connector. It is trained in stages, up to **390-second contexts**, so it can follow whole songs (verse and chorus structure, how a theme develops) instead of 30-second clips.

**Evaluation.** They built **MuCUE**, 16,463 multiple-choice questions over 26 tasks, from pitch and chord recognition to mood, structure and lyrics reasoning. MuFun averages 65.7, more than 15 points above the next model (Qwen2.5-Omni, 50.8). It is weaker on abstract summarisation, where Gemini wins.

**Future work they name.** "Cross-modal applications that connect music with other domains like **video and dance**."

**What this means for MovementRAG.**

1. **Same backbone.** MuFun is built on Qwen3-8B, the same model MovementRAG runs on. A music-aware Qwen3 and a movement-grounded Qwen3 are close relatives and could plausibly be combined, for example as a music front end to the RAG pipeline.
2. **Music understanding comes before movement.** A dancer listens first. MuFun can turn audio into text such as "slow 6/8, minor key, building to a crescendo at 2:10," and MovementRAG can turn that text into movement knowledge. This is DanceChat's pipeline with both halves upgraded.
3. **The MCQ benchmark idea transfers.** MuCUE turns labelled datasets into multiple-choice questions automatically. MovementRAG could grow its test set the same way, for example "Which tradition does the ginga belong to?" with distractors from other notes. That makes evaluation cheaper and less dependent on an LLM judge.

---

## 3. Synthesis: music, dance and drama as one domain of culture

Across the five sources, each modality has its own model:

```
            MUSIC                     MOVEMENT                     STORY / DRAMA
   MuFun, Jukebox, MERT     EDGE, DanceChat, kinemes (UT)        (no model in these papers)
           │                          │                                 │
           └──────── text is the only bridge any of them share ─────────┘
```

Every paper uses **text** as the connector. DanceChat converts music to text and text to motion. MuFun converts audio to text. BloombergGPT converts English to a structured query. UT Austin's kinemes carry text metadata. **Drama, meaning narrative, character, intention and emotion, is missing from all of them**, even though it is often the reason the movement exists.

Many performance traditions never separated the three. The Indian frame shows this most clearly, and the MovementRAG notes already contain it:

- The **Sangeet Natak Akademi** is India's national academy of *music (sangeet), dance and drama (natak)*, run as one institution.
- **Kathak** comes from the *kathakars*, storytellers. Movement, rhythm (tabla and footwork) and narrative are one practice.
- **Masks in Indian dance-drama**, the **ashtanayika** (eight heroine types) and **abhinaya** (expressive acting) are character work carried by the body and timed to music.
- Elsewhere in the notes: **capoeira** joins music (the berimbau and its songs), movement and ritual play. **Butoh** and **physical theatre** blur dance and drama. **Method acting** and **character studies** sit next to choreography.

So the right unit of knowledge for AI is not "dance" but **embodied cultural performance**: something heard, moved and meant at once. MovementRAG's 15 topic folders already cross these lines: `musicality/`, `performance-and-storytelling/`, `choreography-and-improvisation/`, `theory-and-anthropology/` and `body-and-training/`.

**The proposed role.** MovementRAG becomes the **culture knowledge layer**. It is the part of the stack that knows *why*, while the other models handle *what* and *how*:

```
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ 1. PERCEPTION     music audio → MuFun-style model → musical description   │
  │                   motion / video → kineme model (UT-style) → movement tags│
  ├───────────────────────────────────────────────────────────────────────────┤
  │ 2. KNOWLEDGE      MovementRAG: style, history, technique, meaning,        │
  │    (this project) character and context, with citations                  │
  ├───────────────────────────────────────────────────────────────────────────┤
  │ 3. INSTRUCTION    grounded "choreographer" text (DanceChat, done well)    │
  ├───────────────────────────────────────────────────────────────────────────┤
  │ 4. GENERATION     EDGE / DanceChat diffusion → motion (SMPL)              │
  ├───────────────────────────────────────────────────────────────────────────┤
  │ 5. EMBODIMENT     avatar · stage previsualisation · humanoid robot        │
  └───────────────────────────────────────────────────────────────────────────┘
```

Layers 1, 3 and 4 exist in the literature. Layer 2 is missing, and it is the one where curation counts most, which is BloombergGPT's main lesson.

---

## 4. Why this matters for robotics

*(This section is our extrapolation. Of the sources, EDGE and DanceChat mention robotics as an application area, and UT Austin's Chin is a robotics researcher. None of them builds a robot system.)*

Humanoid and social robots are getting capable bodies faster than they are getting an understanding of how humans move *meaningfully*. Movement culture is a large, unused source of that understanding.

| Robotics need | What the literature provides | What MovementRAG adds |
|---|---|---|
| **Expressive, human-legible motion**, e.g. a robot that gestures, greets or moves in a way people read correctly | EDGE/DanceChat generate expressive motion. Kinemes give reusable movement units. | The meaning of gestures and postures in each culture, so the robot greets correctly where it is. |
| **Physical feasibility** | EDGE's joint-angle representation (fixed bone lengths), Contact Consistency Loss and PFC metric. Chin's force/pressure sensors. | Technique knowledge from the body-and-training notes (weight transfer, grounding, breath, safe ranges) as human-readable constraints. |
| **Constraint-aware generation** | EDGE's joint-wise editing: fix the legs for balance, generate the arms. | Which constraints still keep a style recognisable. For example, which parts of a mudra or arm path are essential and which can be simplified. |
| **Following language instructions** | DanceChat's text-to-motion conditioning | A shared vocabulary: "a Kathak chakkar," "a waacking pose," "a capoeira ginga" become instructions with grounded definitions. |
| **Cultural safety and respect** | (none) | Context such as ritual or sacred meaning, attribution, and when *not* to perform something. A robot should not perform a ceremonial dance as entertainment. |
| **Learning from demonstration** | Motion-capture data, AIST++, UT Austin's 500+ recordings | Labels and explanations that make demonstrations understandable and searchable, not just copyable. |

**Concrete robotics scenarios:**

1. **Robot dance partner or teacher's aide.** It listens to the music (MuFun-style), retrieves the style's rules (MovementRAG), generates a constrained sequence (EDGE with legs fixed) and explains each step in words.
2. **Gesture libraries for social robots.** Instead of hand-animating "wave" and "nod," draw on documented gesture vocabularies across cultures and choose context-appropriate ones.
3. **Physical human-robot interaction.** Partner-dance traditions encode lead-and-follow through touch and weight. Combined with force sensing like Chin's, this is a model for safe, readable physical cooperation.
4. **Robots as preservation tools.** A humanoid that can *re-perform* an archived movement, checked against the documentation, gives a demonstration a museum video cannot.

---

## 5. Why this matters in real life

| Area | Application | Pieces used |
|---|---|---|
| **Education** | A dance and theatre tutor that answers "why" questions with sources, links to example videos (CultureTube) and adapts to the student's tradition | MovementRAG (today) plus music understanding |
| **Choreography and theatre** | Previsualisation: describe a scene, its music and its characters, then get a grounded movement draft on an avatar that can be edited joint by joint | Layers 1–5; EDGE editing |
| **Health and therapy** | Dance movement therapy, rehabilitation and somatics. DanceChat names physical rehabilitation as an application. The notes include dance movement therapy, somatics and breath work. | MovementRAG plus feasible motion generation |
| **Cultural preservation** | Document and explain endangered forms. Connect UT Austin-style motion archives to written knowledge and community voices. | Kinemes plus MovementRAG |
| **Accessibility** | Describe movement in words for blind or low-vision audiences. Explain the music–movement link for Deaf audiences. | Movement understanding to text, grounded |
| **Research** | Test claims across traditions (for example UT Austin's Adzogbo–Borno timing link) with both motion evidence and textual history | Kinemes plus RAG |
| **Media and games** | Culturally accurate avatars and NPCs, instead of every character dancing AIST++ street styles | Generation plus a knowledge check |

---

## 6. Design principles taken from the papers

1. **Curate first, scale later** (BloombergGPT). Keep improving `notes/` before any fine-tuning. The data ranked first among their success factors.
2. **Text is the shared space** (DanceChat, MuFun). Keep MovementRAG's outputs structured enough to condition other models, for example a "movement instruction" output mode next to the chat answers.
3. **Evaluate in the domain, with people** (BloombergGPT, EDGE). Use internal questions over borrowed benchmarks, and human calibration because automatic metrics can disagree with experts. MuCUE-style auto-generated multiple-choice questions can grow the test set cheaply.
4. **Long context and structure matter** (MuFun, EDGE). Songs, dances and plays have form (verse and chorus, phrase, act). Retrieval and answers should respect that form, not only isolated facts.
5. **Open by default, consent always** (UT Austin/HAVI against BloombergGPT). Use open weights, cite sources and attribute teachers. Treat community knowledge as belonging to communities.
6. **Physics and culture are both constraints** (EDGE). A movement can be physically impossible or culturally wrong. Check both.

---

## 7. Risks and open questions

- **Cultural flattening.** AIST++ reduces "dance" to 10 street genres, and models trained on it reproduce that bias. A RAG layer helps only if its own notes are broad, so coverage gaps should be tracked explicitly.
- **Appropriation and sacred material.** Some movement is ritual, restricted or owned by a lineage. The system needs a way to mark context and to decline.
- **Hallucinated authority.** A fluent model explaining culture wrongly does more damage than a silent one. Citations, "the notes don't cover this" answers and human review are essential. MovementRAG has the first two, and a human-review step built into its evaluation but not yet carried out. Its first full evaluation shows why they matter: on the 10 questions outside the notes, only 63% of claims were supported, because the model sometimes answers from loosely related sources instead of declining (for example a fluent, cited and unsupported description of *Alarippu*). Citations alone don't prevent this, and declining correctly is the first thing to fix.
- **The text bottleneck.** Words lose much of movement: timing, quality, effort. Long-term, MovementRAG should also retrieve *motion and video* (kinemes, CultureTube timestamps), not only text.
- **Evaluation for drama and meaning.** No benchmark in these papers measures whether a movement *means* the right thing. Designing one is a research contribution in its own right.

---

## 8. Suggested roadmap for MovementRAG

| Stage | Goal | Connection to the papers |
|---|---|---|
| **0. Now** | Cited movement-knowledge chat on Qwen3-8B with a four-layer evaluation, linked to the CultureTube video library (built). First full run: RAG raises key-point recall from 0.25 to 0.79 and faithfulness from 0.45 to 0.95 over the same model without retrieval; declining on out-of-scope questions is the weak spot. | BloombergGPT's curated-data and internal-evaluation lesson, in RAG form |
| **1. Music, dance and drama in one corpus** | Fill gaps in music theory, rhythm systems (tala, clave, timeline patterns) and drama (abhinaya, mask traditions, physical theatre). Tag notes by modality. | The culture synthesis (section 3) |
| **2. Choreographer mode** | Given a music description (tempo, key, mood, genre, cultural context), output short, grounded, cited movement instructions in DanceChat/HumanML3D style | DanceChat, with its stated limitation fixed |
| **3. Music front end** | Plug in an audio-understanding model (a MuFun-style Qwen3-based model if released, or tempo/key extraction) so a song can be the query | MuFun, DanceChat's music caption |
| **4. Motion back end** | Feed choreographer-mode text into an open text- or music-to-motion model (EDGE is open-source) and render on an avatar. Use joint-wise constraints. | EDGE |
| **5. Movement retrieval** | Index motion clips and CultureTube timestamps next to text, and align with open kineme datasets when UT Austin releases them | UT Austin, CultureTube integration |
| **6. Embodiment pilot** | Retarget SMPL output to a simulated humanoid. Check physical feasibility (PFC-style) and cultural appropriateness (RAG check) before any real robot. | EDGE physics, robotics section |

Stages 0–2 fit the current course project and the HPC/vLLM setup. Stages 3–6 are a research agenda.

---

## 9. Conclusion

BloombergGPT showed that a field gets better AI when its knowledge is curated and evaluated on its own terms. EDGE and DanceChat showed that machines can now *generate* convincing dance, and DanceChat showed that language is the bridge to it, while admitting that generic language models don't understand dance. MuFun showed that music understanding can be unified in one open-backbone model and named dance as the next frontier. UT Austin showed that movement can be treated as a language with cultural and geographic context, and that this work should be open.

Across all five, one piece is missing: **a grounded, culturally literate knowledge layer that understands music, dance and drama together.** MovementRAG is a small, working first version of that layer. Today it answers questions with citations. In the future it is the part that tells a generator, an avatar or a robot not only *how* to move, but *what the movement means and when it belongs*.

---

### References

1. Wu, S., İrsoy, O., Lu, S., Dabravolski, V., Dredze, M., Gehrmann, S., Kambadur, P., Rosenberg, D., Mann, G. (2023). *BloombergGPT: A Large Language Model for Finance.* arXiv:2303.17564.
2. Wang, Q., Yang, X., Dong, Y., Govindaraj, N. R., Slabaugh, G., Yuan, S. (2025). *DanceChat: Large Language Model-Guided Music-to-Dance Generation.* arXiv:2506.10574.
3. University of Texas at Austin, College of Fine Arts (Oct 21, 2026). *Dance and engineering professors team up to build an AI model that can read dance movement.* https://finearts.utexas.edu/news/dance-engineering-professors-team-build-ai-model-can-read-dance-movement
4. Tseng, J., Castellon, R., Liu, C. K. (2023). *EDGE: Editable Dance Generation From Music.* CVPR 2023. arXiv:2211.10658.
5. Jiang, Y., Wang, W., Guo, X., Liu, H., Wang, H., Xu, Y., Gu, H., Xie, Z., Luo, C. (2025). *Advancing the Foundation Model for Music Understanding* (MuFun, MuCUE). arXiv:2508.01178.
