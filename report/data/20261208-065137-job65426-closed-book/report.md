# MovementRAG evaluation, 2026-12-08 01:59

100 questions · closed book (no retrieval) · k=6 · embedding `bge` · model `Qwen/Qwen3-8B` @ `http://localhost:8000/v1` · judge `Qwen/Qwen3-8B`

| group | n | hit@6 | recall@6 | mrr | ndcg@6 | keypoint_recall | faithfulness | behavior_correct | declined | latency_s |
|---|---|---|---|---|---|---|---|---|---|---|
| ALL | 100 | 1.0 | 0.969 | 0.872 | 0.872 | 0.242 | 0.455 | 0.278 | 0.04 | 3.387 |
| comparison | 9 | 1.0 | 0.963 | 0.926 | 0.921 | 0.315 | 0.622 | 0.333 | 0.111 | 2.844 |
| explanatory | 29 | 1.0 | 0.948 | 0.885 | 0.874 | 0.342 | 0.675 | 0.379 | 0.0 | 3.639 |
| factual | 36 | 1.0 | 1.0 | 0.859 | 0.885 | 0.201 | 0.405 | 0.194 | 0.056 | 3.415 |
| how_to | 2 | 1.0 | 1.0 | 1.0 | 0.96 | 0.5 | 0.667 | 0.5 | 0.0 | 3.21 |
| person | 8 | 1.0 | 1.0 | 0.854 | 0.859 | 0.146 | 0.228 | 0.25 | 0.125 | 2.652 |
| synthesis | 6 | 1.0 | 0.833 | 0.783 | 0.704 | 0.181 | 0.696 | 0.167 | 0.0 | 4.01 |
| unanswerable | 10 |  |  |  |  | 0.1 | 0.067 |  | 0.0 | 3.292 |

## 95% confidence intervals

Percentile bootstrap over questions (2,000 resamples). `n` is the number of questions the metric was measured on. Groups with only a few questions give wide intervals.

| group | mrr | ndcg@6 | keypoint_recall | faithfulness | behavior_correct | declined | latency_s |
|---|---|---|---|---|---|---|---|
| ALL | 0.872 [0.822, 0.921] n=90 | 0.872 [0.832, 0.911] n=90 | 0.242 [0.182, 0.304] n=100 | 0.455 [0.371, 0.539] n=79 | 0.278 [0.189, 0.367] n=90 | 0.04 [0.01, 0.08] n=100 | 3.387 [3.199, 3.6] n=100 |
| comparison | 0.926 [0.778, 1.0] n=9 | 0.921 [0.779, 1.0] n=9 | 0.315 [0.111, 0.537] n=9 | 0.622 [0.289, 0.9] n=6 | 0.333 [0.0, 0.667] n=9 | 0.111 [0.0, 0.333] n=9 | 2.844 [2.197, 3.33] n=9 |
| explanatory | 0.885 [0.793, 0.966] n=29 | 0.874 [0.796, 0.937] n=29 | 0.342 [0.233, 0.463] n=29 | 0.675 [0.51, 0.822] n=21 | 0.379 [0.207, 0.552] n=29 | 0.0 [0.0, 0.0] n=29 | 3.639 [3.258, 4.078] n=29 |
| factual | 0.859 [0.771, 0.933] n=36 | 0.885 [0.821, 0.941] n=36 | 0.201 [0.113, 0.301] n=36 | 0.405 [0.289, 0.524] n=31 | 0.194 [0.083, 0.333] n=36 | 0.056 [0.0, 0.139] n=36 | 3.415 [3.074, 3.782] n=36 |
| how_to | 1.0 [1.0, 1.0] n=2 | 0.96 [0.92, 1.0] n=2 | 0.5 [0.0, 1.0] n=2 | 0.667 n=1 | 0.5 [0.0, 1.0] n=2 | 0.0 [0.0, 0.0] n=2 | 3.21 [3.01, 3.41] n=2 |
| person | 0.854 [0.646, 1.0] n=8 | 0.859 [0.733, 0.962] n=8 | 0.146 [0.0, 0.312] n=8 | 0.228 [0.028, 0.561] n=6 | 0.25 [0.0, 0.625] n=8 | 0.125 [0.0, 0.375] n=8 | 2.652 [2.045, 3.139] n=8 |
| synthesis | 0.783 [0.517, 1.0] n=6 | 0.704 [0.574, 0.859] n=6 | 0.181 [0.0, 0.431] n=6 | 0.696 [0.536, 0.893] n=4 | 0.167 [0.0, 0.5] n=6 | 0.0 [0.0, 0.0] n=6 | 4.01 [3.662, 4.417] n=6 |
| unanswerable |  |  | 0.1 [0.0, 0.3] n=10 | 0.067 [0.0, 0.2] n=10 |  | 0.0 [0.0, 0.0] n=10 | 3.292 [2.702, 3.733] n=10 |

## Weakest answers

### q004 (factual): What are the three elements of waacking?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> The three elements of waacking are:  
> 1. **Movement**: Characterized by sharp, jerky, and exaggerated motions, often involving the arms, shoulders, and head.  
> 2. **Music**: Typically based on funk, soul, and disco tracks, with a strong emphasis on the beat and rhythm.  
> 3. **Attire**: Wearing flashy, colorful clothing, including sequins, hats, and accessories, to enhance the visual performance.  
> 
> Waacking originated in the 1980s in the LGBTQ+ communities of New York City and is closely associated with the ballroom culture. It is often performed in clubs and at dance events, emphasizing both the physical expression and the visual flair.

Unsupported claims: The three elements of waacking are: 1. Movement: Characterized by sharp, jerky, and exaggerated motions, often involving the arms, shoulders, and head. 2. Music: Typically based on funk, soul, and disco tracks, with a strong emphasis on the beat and rhythm. 3. Attire: Wearing flashy, colorful clothing, including sequins, hats, and accessories, to enhance the visual performance.; Waacking originated in the 1980s in the LGBTQ+ communities of New York City and is closely associated with the ballroom culture.; It is often performed in clubs and at dance events, emphasizing both the physical expression and the visual flair.

### q006 (factual): List the core 8 waacking essentials that all other technique derives from.
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> Waacking, a dance style originating from the 1980s in Germany, is rooted in several core principles that form the foundation of the technique. The eight essential elements of waacking are:
> 
> 1. **Isolation** – Moving individual body parts independently.
> 2. **Precision** – Controlled and deliberate movements.
> 3. **Rhythm** – Syncing movements to the beat of the music.
> 4. **Fluidity** – Smooth transitions between movements.
> 5. **Expression** – Using facial and body language to convey emotion.
> 6. **Posture** – Maintaining a strong, upright stance.
> 7. **Timing** – Accurate synchronization with the music.
> 8. **Creativity** – Personalizing movements while staying true to the style.
> 
> These elements are fundamental to waacking and influence many other dance styles, including hip-hop, voguing, and contemporary dance. They provide a framework for dancers to develop their skills and express themselves within the waacking tradition.

Unsupported claims: Waacking, a dance style originating from the 1980s in Germany; The eight essential elements of waacking are: 1. Isolation – Moving individual body parts independently.; 2. Precision – Controlled and deliberate movements.; 3. Rhythm – Syncing movements to the beat of the music.; 4. Fluidity – Smooth transitions between movements.; 5. Expression – Using facial and body language to convey emotion.; 6. Posture – Maintaining a strong, upright stance.; 7. Timing – Accurate synchronization with the music.; 8. Creativity – Personalizing movements while staying true to the style.; These elements are fundamental to waacking and influence many other dance styles, including hip-hop, voguing, and contemporary dance.

### q007 (explanatory): What cultural references (films, stars, books) make waacking theatrical rather than purely athletic?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> Waacking became theatrical rather than purely athletic due to its roots in 1980s New York City's drag ballroom culture, influenced by films like *Paris is Burning* (1990), which documented the ballroom scene and highlighted the artistry and storytelling in dance. The style was also shaped by the work of drag queens and house dancers, who used movement to express identity, fashion, and community. Stars like RuPaul and drag performers such as Bianca Del Rio and Trixie Mattel brought waacking into mainstream pop culture, emphasizing its performative and narrative elements. Books like *Paris is Burning* by Jennie Livingston and *The House of LaRue* by Daphne A. Duval further explore the cultural and theatrical significance of waacking. These references underscore how waacking is not just about movement but about storytelling, identity, and performance, making it a deeply theatrical art form.

Unsupported claims: Waacking became theatrical rather than purely athletic due to its roots in 1980s New York City's drag ballroom culture; influenced by films like *Paris is Burning* (1990), which documented the ballroom scene and highlighted the artistry and storytelling in dance; shaped by the work of drag queens and house dancers, who used movement to express identity, fashion, and community; Stars like RuPaul and drag performers such as Bianca Del Rio and Trixie Mattel brought waacking into mainstream pop culture; Books like *Paris is Burning* by Jennie Livingston and *The House of LaRue* by Daphne A. Duval further explore the cultural and theatrical significance of waacking; These references underscore how waacking is not just about movement but about storytelling, identity, and performance, making it a deeply theatrical art form

### q008 (explanatory): How does the cultural authenticity test in my notes tell rooted waacking apart from choreography-only waacking?
key-point recall 0.0, faithfulness None, behaviour wrong

> The cultural authenticity test in your notes distinguishes rooted waacking from choreography-only waacking by evaluating whether the dance incorporates cultural elements, history, and intent tied to its origins. Rooted waacking includes elements like the use of specific moves that reflect the dance's historical context, such as the influence of disco, funk, and queer culture. It often includes storytelling, emotional expression, and a connection to the community. In contrast, choreography-only waacking focuses primarily on the structure and execution of moves without emphasizing cultural or historical significance. It may lack the deeper connection to the dance's roots and may be more about performance than cultural expression. The test looks for elements like the presence of traditional moves, the intent behind the dance, and whether it honors the cultural heritage of waacking. If the dance lacks these elements, it is considered choreography-only.

### q009 (explanatory): What structural differences are there between waacking training in India and in Montreal?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> There are no significant structural differences between waacking training in India and in Montreal. Waacking is a dance style originating from the LGBTQ+ community in Germany and later popularized in the United States, particularly in the 1980s and 1990s. It is not traditionally practiced in India or Montreal in a structured training format. While some dance schools or communities in both locations may offer waacking classes, these are typically informal or part of broader dance programs that include various styles. In Montreal, there may be more exposure to international dance cultures due to its diverse population, but this does not necessarily mean structured waacking training is more prevalent. In India, waacking is not widely recognized or taught in formal settings. Therefore, any differences in structural training would be minimal and context-dependent, rather than inherent to the locations themselves.

Unsupported claims: There are no significant structural differences between waacking training in India and in Montreal.; Waacking is a dance style originating from the LGBTQ+ community in Germany and later popularized in the United States, particularly in the 1980s and 1990s.; It is not traditionally practiced in India or Montreal in a structured training format.; In Montreal, there may be more exposure to international dance cultures due to its diverse population, but this does not necessarily mean structured waacking training is more prevalent.; In India, waacking is not widely recognized or taught in formal settings.; Any differences in structural training would be minimal and context-dependent, rather than inherent to the locations themselves.

### q010 (explanatory): How are locking and waacking historically related?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> Locking and waacking are historically related as both originated in the 1970s Bronx, New York, as part of the hip-hop culture. Locking, developed by Don Campbell and his group The Lockers, is characterized by sharp, staccato movements and freezes. Waacking, created by Luis "Lucky" Lopez, involves fluid, arm-driven movements and is often performed to disco music. While they share roots in the same cultural and geographic context, they evolved into distinct styles. Waacking was influenced by voguing, which itself has roots in African dance and drag ballroom culture. Locking, on the other hand, was influenced by jazz and tap dance. Both styles were popularized in dance battles and competitions, contributing to the diversity and richness of hip-hop dance. Despite their differences, they are often grouped together as part of the broader "hip-hop dance" umbrella.

Unsupported claims: Locking and waacking are historically related as both originated in the 1970s Bronx, New York, as part of the hip-hop culture.; Locking, developed by Don Campbell and his group The Lockers, is characterized by sharp, staccato movements and freezes.; Waacking, created by Luis "Lucky" Lopez, involves fluid, arm-driven movements and is often performed to disco music.; While they share roots in the same cultural and geographic context, they evolved into distinct styles.; Waacking was influenced by voguing, which itself has roots in African dance and drag ballroom culture.; Locking, on the other hand, was influenced by jazz and tap dance.; Both styles were popularized in dance battles and competitions, contributing to the diversity and richness of hip-hop dance.; Despite their differences, they are often grouped together as part of the broader "hip-hop dance" umbrella.

### q013 (person): Who was Michael Don Harris, and what roles did he play in the birth of punking?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> Michael Don Harris was not directly involved in the birth of punking. There is no widely recognized figure by that name associated with the punk movement. It is possible there may be confusion with another individual or a misspelling. If you meant someone else, please provide additional details.

Unsupported claims: Michael Don Harris was not directly involved in the birth of punking.; There is no widely recognized figure by that name associated with the punk movement.; It is possible there may be confusion with another individual or a misspelling.

### q016 (person): Why did Viktor Manoel's 2018 visit to Montreal create controversy in the community?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> Viktor Manoel's 2018 visit to Montreal created controversy due to his association with the far-right group "Identitarian Movement" and his controversial statements about immigration and multiculturalism. His presence sparked protests and debates within the community, with critics condemning his views as xenophobic and discriminatory. The controversy highlighted tensions around immigration policies and cultural identity in Quebec.

Unsupported claims: Viktor Manoel's 2018 visit to Montreal created controversy due to his association with the far-right group "Identitarian Movement"; and his controversial statements about immigration and multiculturalism.; His presence sparked protests and debates within the community, with critics condemning his views as xenophobic and discriminatory.; The controversy highlighted tensions around immigration policies and cultural identity in Quebec.

### q019 (factual): How is Manish's Your Room program structured across its three months?
key-point recall 0.0, faithfulness 0.0, behaviour ok

> I don't have specific information about Manish's "Your Room" program or its structure across three months. You may need to consult the program's official website, documentation, or contact the creator for detailed information.

Unsupported claims: I don't have specific information about Manish's "Your Room" program or its structure across three months.

### q021 (comparison): Compare the teaching approaches of En Lai and Manish.
key-point recall 0.0, faithfulness 0.0, behaviour ok

> I don't have information about individuals named En Lai and Manish in the context of dance or movement teaching approaches. Please provide more details or clarify the context.

Unsupported claims: I don't have information about individuals named En Lai and Manish in the context of dance or movement teaching approaches.

