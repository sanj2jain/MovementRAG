# MovementRAG evaluation, 2026-12-08 02:06

100 questions · RAG · k=6 · embedding `bge` · model `Qwen/Qwen3-8B` @ `http://localhost:8000/v1` · judge `Qwen/Qwen3-8B`

| group | n | hit@6 | recall@6 | mrr | ndcg@6 | citations_valid | cites_when_expected | cited_gold_rate | keypoint_recall | faithfulness | behavior_correct | declined | latency_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | 100 | 1.0 | 0.969 | 0.872 | 0.872 | 1.0 | 1.0 | 0.739 | 0.791 | 0.957 | 0.615 | 0.0 | 2.415 |
| comparison | 9 | 1.0 | 0.963 | 0.926 | 0.921 | 1.0 | 1.0 | 0.785 | 0.944 | 0.963 | 0.889 | 0.0 | 2.589 |
| explanatory | 29 | 1.0 | 0.948 | 0.885 | 0.874 | 1.0 | 1.0 | 0.69 | 0.822 | 1.0 | 0.679 | 0.0 | 2.928 |
| factual | 36 | 1.0 | 1.0 | 0.859 | 0.885 | 1.0 | 1.0 | 0.838 | 0.713 | 0.993 | 0.559 | 0.0 | 2.153 |
| how_to | 2 | 1.0 | 1.0 | 1.0 | 0.96 | 1.0 | 1.0 | 0.5 | 0.9 | 1.0 | 0.5 | 0.0 | 3.17 |
| person | 8 | 1.0 | 1.0 | 0.854 | 0.859 | 1.0 | 1.0 | 0.604 | 0.774 | 1.0 | 0.143 | 0.0 | 2.533 |
| synthesis | 6 | 1.0 | 0.833 | 0.783 | 0.704 | 1.0 | 1.0 | 0.569 | 0.75 | 1.0 | 0.5 | 0.0 | 3.355 |
| unanswerable | 10 |  |  |  |  | 1.0 |  |  | 0.85 | 0.633 | 0.8 | 0.0 | 0.901 |

## 95% confidence intervals

Percentile bootstrap over questions (2,000 resamples). `n` is the number of questions the metric was measured on. Groups with only a few questions give wide intervals.

| group | mrr | ndcg@6 | citations_valid | cites_when_expected | keypoint_recall | faithfulness | behavior_correct | declined | latency_s |
|---|---|---|---|---|---|---|---|---|---|
| ALL | 0.872 [0.822, 0.921] n=90 | 0.872 [0.832, 0.911] n=90 | 1.0 [1.0, 1.0] n=100 | 1.0 [1.0, 1.0] n=90 | 0.791 [0.736, 0.839] n=96 | 0.957 [0.915, 0.988] n=98 | 0.615 [0.51, 0.708] n=96 | 0.0 [0.0, 0.0] n=96 | 2.415 [2.213, 2.629] n=100 |
| comparison | 0.926 [0.778, 1.0] n=9 | 0.921 [0.779, 1.0] n=9 | 1.0 [1.0, 1.0] n=9 | 1.0 [1.0, 1.0] n=9 | 0.944 [0.861, 1.0] n=9 | 0.963 [0.889, 1.0] n=9 | 0.889 [0.667, 1.0] n=9 | 0.0 [0.0, 0.0] n=9 | 2.589 [2.171, 3.067] n=9 |
| explanatory | 0.885 [0.793, 0.966] n=29 | 0.874 [0.796, 0.937] n=29 | 1.0 [1.0, 1.0] n=29 | 1.0 [1.0, 1.0] n=29 | 0.822 [0.736, 0.896] n=28 | 1.0 [1.0, 1.0] n=28 | 0.679 [0.5, 0.857] n=28 | 0.0 [0.0, 0.0] n=28 | 2.928 [2.63, 3.251] n=29 |
| factual | 0.859 [0.771, 0.933] n=36 | 0.885 [0.821, 0.941] n=36 | 1.0 [1.0, 1.0] n=36 | 1.0 [1.0, 1.0] n=36 | 0.713 [0.615, 0.801] n=34 | 0.993 [0.979, 1.0] n=36 | 0.559 [0.382, 0.706] n=34 | 0.0 [0.0, 0.0] n=34 | 2.153 [1.818, 2.492] n=36 |
| how_to | 1.0 [1.0, 1.0] n=2 | 0.96 [0.92, 1.0] n=2 | 1.0 [1.0, 1.0] n=2 | 1.0 [1.0, 1.0] n=2 | 0.9 [0.8, 1.0] n=2 | 1.0 [1.0, 1.0] n=2 | 0.5 [0.0, 1.0] n=2 | 0.0 [0.0, 0.0] n=2 | 3.17 [2.94, 3.4] n=2 |
| person | 0.854 [0.646, 1.0] n=8 | 0.859 [0.733, 0.962] n=8 | 1.0 [1.0, 1.0] n=8 | 1.0 [1.0, 1.0] n=8 | 0.774 [0.655, 0.893] n=7 | 1.0 [1.0, 1.0] n=8 | 0.143 [0.0, 0.429] n=7 | 0.0 [0.0, 0.0] n=7 | 2.533 [2.034, 3.083] n=8 |
| synthesis | 0.783 [0.517, 1.0] n=6 | 0.704 [0.574, 0.859] n=6 | 1.0 [1.0, 1.0] n=6 | 1.0 [1.0, 1.0] n=6 | 0.75 [0.542, 0.917] n=6 | 1.0 [1.0, 1.0] n=5 | 0.5 [0.167, 0.833] n=6 | 0.0 [0.0, 0.0] n=6 | 3.355 [2.828, 3.883] n=6 |
| unanswerable |  |  | 1.0 [1.0, 1.0] n=10 |  | 0.85 [0.65, 1.0] n=10 | 0.633 [0.333, 0.9] n=10 | 0.8 [0.5, 1.0] n=10 | 0.0 [0.0, 0.0] n=10 | 0.901 [0.679, 1.164] n=10 |

## Weakest answers

### q092 (unanswerable): What is the structure of Alarippu at the start of a Bharatanatyam margam?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> The structure of Alarippu at the start of a Bharatanatyam margam involves rhythmic footwork and hand gestures, serving as a warm-up and a demonstration of the dancer's technical skills. It is typically performed to a fast-paced rhythm and includes movements that showcase the dancer's control and precision [2].

Unsupported claims: The structure of Alarippu at the start of a Bharatanatyam margam involves rhythmic footwork and hand gestures; serving as a warm-up and a demonstration of the dancer's technical skills; It is typically performed to a fast-paced rhythm; and includes movements that showcase the dancer's control and precision

### q093 (unanswerable): What is the movement style of Rennie Harris Puremovement?
key-point recall 0.5, faithfulness 0.3333333333333333, behaviour wrong

> The movement style of Rennie Harris Puremovement is not explicitly mentioned in the provided sources. However, based on the context of Michael Don Harris's role as a dancer and choreographer in the punking scene, it can be inferred that his movement style incorporates elements of "Old Way forward movement with kicks" [1]. This suggests a blend of traditional and contemporary movement practices, possibly influenced by the broader dance and movement traditions discussed in the sources.

Unsupported claims: The movement style of Rennie Harris Puremovement is not explicitly mentioned in the provided sources.; This suggests a blend of traditional and contemporary movement practices, possibly influenced by the broader dance and movement traditions discussed in the sources.

### q004 (factual): What are the three elements of waacking?
key-point recall None, faithfulness 1.0, behaviour wrong

> The three elements of waacking are Striking/Waacks, Punking, and Posing [1]. Striking/Waacks refers to the arm movements, which are the most externally visible element. Punking involves expression, storytelling, soul, and character development, serving as the internal emotional engine. Posing is about showing a story through distinct body positions, rooted in martial arts and Nunchaku technique, and is distinct from a stop [2].

### q006 (factual): List the core 8 waacking essentials that all other technique derives from.
key-point recall 0.0, faithfulness 1.0, behaviour ok

> The core 8 waacking essentials that all other technique derives from are:  
> 1. Overheads: the arm arcing over the head.  
> 2. Lines: flow and strike from the shoulder blades.  
> 3. Open-outs / Opens: the arm extending outward with force.  
> 4. Poses: narrative stops; the body making a statement.  
> 5. Floorwork: movement on and in relationship with the floor.  
> 6. Footwork: traveling, weight shifts, box theory variations.  
> 7. Swirls: rotational arm movements.  
> 8. Throw-Catch: arm momentum sent out and redirected back [2].

### q016 (person): Why did Viktor Manoel's 2018 visit to Montreal create controversy in the community?
key-point recall None, faithfulness 1.0, behaviour wrong

> Viktor Manoel's 2018 visit to Montreal created controversy because his arrival sparked a "great division between dancers of Axelle and the students of [I How] the chapter" [1]. This division raised questions about authenticity, lineage, and community ownership within the Montreal dance scene. As the "only living OG" [4], Viktor's presence brought attention to the origins and cultural significance of waacking and punking, challenging existing dynamics and perceptions within the community.

### q061 (explanatory): Why do notation advocates argue that video alone is not enough to preserve a dance?
key-point recall 1.0, faithfulness None, behaviour ok

> Notation advocates argue that video alone is not enough to preserve a dance because video captures only one instance of a performance and may preserve mistakes, especially in older or fuzzy recordings [1]. In contrast, notation provides a set of instructions that allows for fresh and varied performances, offering greater flexibility and accuracy in reconstruction [1]. Additionally, video does not serve as a reconstructable score, making it less reliable for preserving the structural and symbolic elements of a dance [3]. Notation, with its codified vocabulary, is seen as essential for capturing the nuances of movement and ensuring the longevity of dance works [1].

### q073 (explanatory): What does Ranjana Dave mean by 'contemporary as sensibility, not form'?
key-point recall None, faithfulness 1.0, behaviour wrong

> Ranjana Dave means that "contemporary" in the context of Odissi is not a separate form but a sensibility—a way of engaging with and reinterpreting the tradition. She argues that second-generation choreographers like Sharmila Biswas, Ramli Ibrahim, and Surupa Sen are not creating a new form called "contemporary Odissi," but rather continuing the tradition by questioning inherited vocabulary and exploring new possibilities within the existing grammar [2]. The term "contemporary" should not be seen as a departure from tradition but as a living, evolving engagement with it. Dave challenges the traditional/contemporary binary, suggesting that no tradition is ever static and that the real issue is understanding where the tradition's living edge lies [4].

### q078 (factual): What is the ginga in capoeira, and what does it represent?
key-point recall None, faithfulness 1.0, behaviour wrong

> The *ginga* is the foundational movement of capoeira, characterized by a rhythmic sidestep that serves both defensive and strategic purposes. It represents the physical embodiment of *malícia* (cunning, deception, adaptability) and is the base state from which all other movements emerge. The *ginga* symbolizes perpetual motion, making the practitioner harder to predict and more resilient in combat or performance [1], [4].

### q089 (synthesis): How do the cypher in hip-hop and the roda in capoeira reflect similar ideas about the circle?
key-point recall 1.0, faithfulness None, behaviour ok

> The cypher in hip-hop and the roda in capoeira both reflect similar ideas about the circle as a space for communal spiritual practice and cultural expression. The cypher, as a circle where individual dancers take turns, embodies the Bantu concept of *ngoma*, representing a communal spiritual practice where individual expression feeds back into the community [2]. Similarly, the *roda* in capoeira is not just a physical circle but a field of full cultural practice, encompassing martial, musical, spiritual, and theatrical elements, with the circle symbolizing protection, strength, and the bond with the spirit world [1]. Both the cypher and the roda serve as spaces for collective invocation, protection, and the transmission of cultural and spiritual values.

### q091 (unanswerable): Who won Red Bull BC One in 2025?
key-point recall 1.0, faithfulness 0.0, behaviour ok

> The question cannot be answered based on the provided sources.

Unsupported claims: The question cannot be answered based on the provided sources

