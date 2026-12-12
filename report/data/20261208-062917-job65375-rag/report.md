# MovementRAG evaluation, 2026-12-08 01:43

100 questions · RAG · k=6 · embedding `bge` · model `Qwen/Qwen3-8B` @ `http://localhost:8000/v1` · judge `Qwen/Qwen3-8B`

| group | n | hit@6 | recall@6 | mrr | ndcg@6 | citations_valid | cites_when_expected | cited_gold_rate | keypoint_recall | faithfulness | behavior_correct | declined | latency_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | 100 | 1.0 | 0.969 | 0.872 | 0.872 | 1.0 | 1.0 | 0.757 | 0.799 | 0.96 | 0.632 | 0.0 | 2.396 |
| comparison | 9 | 1.0 | 0.963 | 0.926 | 0.921 | 1.0 | 1.0 | 0.841 | 0.938 | 1.0 | 0.75 | 0.0 | 2.603 |
| explanatory | 29 | 1.0 | 0.948 | 0.885 | 0.874 | 1.0 | 1.0 | 0.698 | 0.765 | 1.0 | 0.714 | 0.0 | 2.863 |
| factual | 36 | 1.0 | 1.0 | 0.859 | 0.885 | 1.0 | 1.0 | 0.843 | 0.771 | 1.0 | 0.6 | 0.0 | 2.136 |
| how_to | 2 | 1.0 | 1.0 | 1.0 | 0.96 | 1.0 | 1.0 | 0.417 | 0.9 | 1.0 | 0.5 | 0.0 | 2.77 |
| person | 8 | 1.0 | 1.0 | 0.854 | 0.859 | 1.0 | 1.0 | 0.667 | 0.778 | 0.952 | 0.333 | 0.0 | 2.447 |
| synthesis | 6 | 1.0 | 0.833 | 0.783 | 0.704 | 1.0 | 1.0 | 0.639 | 0.833 | 1.0 | 0.333 | 0.0 | 3.543 |
| unanswerable | 10 |  |  |  |  | 1.0 |  |  | 0.85 | 0.65 | 0.8 | 0.0 | 0.982 |

## 95% confidence intervals

Percentile bootstrap over questions (2,000 resamples). `n` is the number of questions the metric was measured on. Groups with only a few questions give wide intervals.

| group | mrr | ndcg@6 | citations_valid | cites_when_expected | keypoint_recall | faithfulness | behavior_correct | declined | latency_s |
|---|---|---|---|---|---|---|---|---|---|
| ALL | 0.872 [0.822, 0.921] n=90 | 0.872 [0.832, 0.911] n=90 | 1.0 [1.0, 1.0] n=100 | 1.0 [1.0, 1.0] n=90 | 0.799 [0.745, 0.846] n=95 | 0.96 [0.919, 0.991] n=95 | 0.632 [0.526, 0.726] n=95 | 0.0 [0.0, 0.0] n=95 | 2.396 [2.192, 2.601] n=100 |
| comparison | 0.926 [0.778, 1.0] n=9 | 0.921 [0.779, 1.0] n=9 | 1.0 [1.0, 1.0] n=9 | 1.0 [1.0, 1.0] n=9 | 0.938 [0.844, 1.0] n=8 | 1.0 [1.0, 1.0] n=9 | 0.75 [0.375, 1.0] n=8 | 0.0 [0.0, 0.0] n=8 | 2.603 [2.242, 3.002] n=9 |
| explanatory | 0.885 [0.793, 0.966] n=29 | 0.874 [0.796, 0.937] n=29 | 1.0 [1.0, 1.0] n=29 | 1.0 [1.0, 1.0] n=29 | 0.765 [0.654, 0.86] n=28 | 1.0 [1.0, 1.0] n=29 | 0.714 [0.536, 0.857] n=28 | 0.0 [0.0, 0.0] n=28 | 2.863 [2.605, 3.142] n=29 |
| factual | 0.859 [0.771, 0.933] n=36 | 0.885 [0.821, 0.941] n=36 | 1.0 [1.0, 1.0] n=36 | 1.0 [1.0, 1.0] n=36 | 0.771 [0.695, 0.848] n=35 | 1.0 [1.0, 1.0] n=32 | 0.6 [0.429, 0.771] n=35 | 0.0 [0.0, 0.0] n=35 | 2.136 [1.777, 2.496] n=36 |
| how_to | 1.0 [1.0, 1.0] n=2 | 0.96 [0.92, 1.0] n=2 | 1.0 [1.0, 1.0] n=2 | 1.0 [1.0, 1.0] n=2 | 0.9 [0.8, 1.0] n=2 | 1.0 [1.0, 1.0] n=2 | 0.5 [0.0, 1.0] n=2 | 0.0 [0.0, 0.0] n=2 | 2.77 [2.49, 3.05] n=2 |
| person | 0.854 [0.646, 1.0] n=8 | 0.859 [0.733, 0.962] n=8 | 1.0 [1.0, 1.0] n=8 | 1.0 [1.0, 1.0] n=8 | 0.778 [0.708, 0.875] n=6 | 0.952 [0.857, 1.0] n=7 | 0.333 [0.0, 0.667] n=6 | 0.0 [0.0, 0.0] n=6 | 2.447 [2.019, 2.921] n=8 |
| synthesis | 0.783 [0.517, 1.0] n=6 | 0.704 [0.574, 0.859] n=6 | 1.0 [1.0, 1.0] n=6 | 1.0 [1.0, 1.0] n=6 | 0.833 [0.667, 0.958] n=6 | 1.0 [1.0, 1.0] n=6 | 0.333 [0.0, 0.667] n=6 | 0.0 [0.0, 0.0] n=6 | 3.543 [3.027, 4.015] n=6 |
| unanswerable |  |  | 1.0 [1.0, 1.0] n=10 |  | 0.85 [0.65, 1.0] n=10 | 0.65 [0.35, 0.9] n=10 | 0.8 [0.5, 1.0] n=10 | 0.0 [0.0, 0.0] n=10 | 0.982 [0.693, 1.389] n=10 |

## Weakest answers

### q092 (unanswerable): What is the structure of Alarippu at the start of a Bharatanatyam margam?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> The structure of Alarippu at the start of a Bharatanatyam margam involves rhythmic footwork and hand gestures, serving as an introductory piece that showcases the dancer's technical skills. It is typically performed to a fast tempo and includes elements like nritta (pure dance) and abhinaya (expression). [2]

Unsupported claims: The structure of Alarippu at the start of a Bharatanatyam margam involves rhythmic footwork and hand gestures; serving as an introductory piece that showcases the dancer's technical skills; It is typically performed to a fast tempo; and includes elements like nritta (pure dance) and abhinaya (expression)

### q065 (factual): What is a rasa, and what are the nine rasas?
key-point recall 0.5, faithfulness None, behaviour wrong

> A rasa is an aesthetic state created by the performer to evoke a specific emotional experience in the audience, rather than expressing personal emotions [6]. The nine rasas, as described in the Natyashastra, are:
> 
> 1. **Sringara** – Erotic / romantic love  
> 2. **Hasya** – Comic / humorous  
> 3. **Karuna** – Compassionate / pathos  
> 4. **Raudra** – Violent / angry  
> 5. **Veera** – Heroic / courageous  
> 6. **Bhayanaka** – Fearful / terrifying  
> 7. **Vibhatsa** – Disgusted / repulsive  
> 8. **Abhutha** – Wonder / marvelous  
> 9. **Shanta** – Peaceful / tranquil  
> 
> These rasas are fundamental to Indian classical dance and music, providing a framework for creating emotional depth in performance [3].

### q016 (person): Why did Viktor Manoel's 2018 visit to Montreal create controversy in the community?
key-point recall None, faithfulness 0.6666666666666666, behaviour wrong

> Viktor Manoel's 2018 visit to Montreal created controversy because his arrival sparked a "great division between dancers of Axelle and the students of [I How] the chapter" [1]. This division raised questions about authenticity, lineage, and community ownership within the local dance scene. As the "only living OG" [4], Viktor's presence challenged existing dynamics and prompted debates about the cultural and historical significance of the dance form in the community.

Unsupported claims: As the 'only living OG', Viktor's presence challenged existing dynamics and prompted debates about the cultural and historical significance of the dance form in the community

### q078 (factual): What is the ginga in capoeira, and what does it represent?
key-point recall 0.75, faithfulness None, behaviour ok

> The *ginga* is the foundational movement of capoeira, characterized by a rhythmic sidestep that embodies *malícia* (cunning, deception, adaptability). It serves both defensive and strategic purposes, making the practitioner a harder target and creating deception to mislead opponents. The *ginga* represents the perpetual motion and adaptability central to capoeira, reflecting its Afro-Brazilian roots and the philosophy of resilience and survival [1], [4].

### q004 (factual): What are the three elements of waacking?
key-point recall None, faithfulness 1.0, behaviour wrong

> The three elements of waacking are Striking/Waacks, Punking, and Posing [1], [2]. Striking/Waacks refers to the arm movements, which are the most externally visible element. Punking involves expression, storytelling, soul, and character development, acting as the internal emotional engine. Posing is about showing a story through distinct body positions, rooted in martial arts and Nunchaku techniques, and is different from a simple stop [1], [2].

### q005 (explanatory): What music did MichaelAngelo actually play for punking, and why is 'waacking is done on disco music' a misconception?
key-point recall 0.0, faithfulness 1.0, behaviour ok

> MichaelAngelo (Michael Don Harris) played soul records rather than primarily disco music for punking [3]. The misconception that "waacking is done on disco music" arises because mainstream exposure often associated the dance with disco, whereas its cultural authenticity is rooted in soul records, their breaks, and emotional climaxes [6]. This association with disco overshadowed the original musical context, which was more aligned with soul and funk, emphasizing emotional expression and slower tempos.

### q018 (factual): What is the vertical roll, and why does En Lai call it the 'father of all rolls'?
key-point recall 1.0, faithfulness None, behaviour ok

> The vertical roll is a foundational movement in waacking, characterized by three sequential contact points: the front point of the shoulder, the back point of the shoulder, and the resting arm position (usually on the thigh) [2]. En Lai refers to it as the "father of all rolls" because mastering this roll unlocks all subsequent roll variations, serving as the basis for other roll techniques [2]. It is considered foundational rather than stylistic, emphasizing its essential role in the technical vocabulary of waacking [1].

### q042 (comparison): How does Gaga, developed by Ohad Naharin, approach movement differently from codified techniques?
key-point recall None, faithfulness 1.0, behaviour wrong

> Gaga, developed by Ohad Naharin, approaches movement through a somatic and imaginative framework rather than codified techniques. It emphasizes listening to the body's internal sensations over external appearance [1]. Movement is guided by mental imagery and visualization, allowing for organic and efficient motion without unnecessary effort [1]. Unlike traditional techniques that focus on specific forms or styles, Gaga encourages improvisation and personal expression based on somatic experience [3]. It also avoids the use of mirrors, promoting movement guided by sensing and imagining rather than visual feedback [3]. This approach fosters a deeper connection between the dancer and their body, emphasizing pleasure and freedom in movement [1]. In contrast, codified techniques typically involve structured forms, precise movements, and a focus on external execution.

### q047 (factual): What are the five elements of dance used in movement analysis?
key-point recall 1.0, faithfulness None, behaviour ok

> The five elements of dance used in movement analysis are Body, Space, Time, Energy, and Relationship [1]. These elements serve as the fundamental building blocks for analyzing and understanding movement in dance. They are interconnected and each contributes to the overall expression and interpretation of dance [2].

### q055 (explanatory): What is the critique of the Expression Theory in Snoeyenbos and Knapp's paper?
key-point recall None, faithfulness 1.0, behaviour wrong

> The critique of the Expression Theory in Snoeyenbos and Knapp's paper is that it is subjectively irreducible, failing to provide objective criteria for criticism and a defensible basis for dance education. The theory suggests that dance is fundamentally about communicating emotion, but this approach lacks teachable standards and measurable outcomes. The authors argue that the Expression Theory collapses various forms of movement intention—such as repeating sequences, synchronizing, exploring non-aesthetic qualities, and expressing emotions—into a single category, thereby losing the distinctions that make each meaningful. They propose a five-part alternative framework that includes identification, description, aesthetic qualities, expression, and evaluation, which offers a more objective and cognitively oriented model for dance theory and education [1], [2], [4].

