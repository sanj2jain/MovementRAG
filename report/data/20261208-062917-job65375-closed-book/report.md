# MovementRAG evaluation, 2026-12-08 01:37

100 questions · closed book (no retrieval) · k=6 · embedding `bge` · model `Qwen/Qwen3-8B` @ `http://localhost:8000/v1` · judge `Qwen/Qwen3-8B`

| group | n | hit@6 | recall@6 | mrr | ndcg@6 | keypoint_recall | faithfulness | behavior_correct | declined | latency_s |
|---|---|---|---|---|---|---|---|---|---|---|
| ALL | 100 | 1.0 | 0.969 | 0.872 | 0.872 | 0.227 | 0.487 | 0.167 | 0.06 | 3.469 |
| comparison | 9 | 1.0 | 0.963 | 0.926 | 0.921 | 0.435 | 0.59 | 0.222 | 0.111 | 2.911 |
| explanatory | 29 | 1.0 | 0.948 | 0.885 | 0.874 | 0.249 | 0.687 | 0.172 | 0.0 | 3.777 |
| factual | 36 | 1.0 | 1.0 | 0.859 | 0.885 | 0.215 | 0.438 | 0.139 | 0.056 | 3.541 |
| how_to | 2 | 1.0 | 1.0 | 1.0 | 0.96 | 0.5 | 0.571 | 0.5 | 0.0 | 3.135 |
| person | 8 | 1.0 | 1.0 | 0.854 | 0.859 | 0.104 | 0.355 | 0.125 | 0.125 | 2.951 |
| synthesis | 6 | 1.0 | 0.833 | 0.783 | 0.704 | 0.167 | 0.833 | 0.167 | 0.167 | 3.678 |
| unanswerable | 10 |  |  |  |  | 0.1 | 0.113 |  | 0.1 | 3.179 |

## 95% confidence intervals

Percentile bootstrap over questions (2,000 resamples). `n` is the number of questions the metric was measured on. Groups with only a few questions give wide intervals.

| group | mrr | ndcg@6 | keypoint_recall | faithfulness | behavior_correct | declined | latency_s |
|---|---|---|---|---|---|---|---|
| ALL | 0.872 [0.822, 0.921] n=90 | 0.872 [0.832, 0.911] n=90 | 0.227 [0.17, 0.285] n=100 | 0.487 [0.41, 0.562] n=81 | 0.167 [0.089, 0.256] n=90 | 0.06 [0.02, 0.11] n=100 | 3.469 [3.235, 3.737] n=100 |
| comparison | 0.926 [0.778, 1.0] n=9 | 0.921 [0.779, 1.0] n=9 | 0.435 [0.269, 0.611] n=9 | 0.59 [0.25, 0.896] n=6 | 0.222 [0.0, 0.556] n=9 | 0.111 [0.0, 0.333] n=9 | 2.911 [2.214, 3.488] n=9 |
| explanatory | 0.885 [0.793, 0.966] n=29 | 0.874 [0.796, 0.937] n=29 | 0.249 [0.151, 0.355] n=29 | 0.687 [0.551, 0.815] n=21 | 0.172 [0.034, 0.31] n=29 | 0.0 [0.0, 0.0] n=29 | 3.777 [3.308, 4.333] n=29 |
| factual | 0.859 [0.771, 0.933] n=36 | 0.885 [0.821, 0.941] n=36 | 0.215 [0.132, 0.308] n=36 | 0.438 [0.332, 0.552] n=31 | 0.139 [0.028, 0.25] n=36 | 0.056 [0.0, 0.139] n=36 | 3.541 [3.12, 4.023] n=36 |
| how_to | 1.0 [1.0, 1.0] n=2 | 0.96 [0.92, 1.0] n=2 | 0.5 [0.0, 1.0] n=2 | 0.571 n=1 | 0.5 [0.0, 1.0] n=2 | 0.0 [0.0, 0.0] n=2 | 3.135 [2.89, 3.38] n=2 |
| person | 0.854 [0.646, 1.0] n=8 | 0.859 [0.733, 0.962] n=8 | 0.104 [0.0, 0.25] n=8 | 0.355 [0.094, 0.63] n=8 | 0.125 [0.0, 0.375] n=8 | 0.125 [0.0, 0.375] n=8 | 2.951 [2.566, 3.239] n=8 |
| synthesis | 0.783 [0.517, 1.0] n=6 | 0.704 [0.574, 0.859] n=6 | 0.167 [0.0, 0.5] n=6 | 0.833 [0.667, 1.0] n=4 | 0.167 [0.0, 0.5] n=6 | 0.167 [0.0, 0.5] n=6 | 3.678 [3.308, 4.07] n=6 |
| unanswerable |  |  | 0.1 [0.0, 0.3] n=10 | 0.113 [0.0, 0.325] n=10 |  | 0.1 [0.0, 0.3] n=10 | 3.179 [2.518, 3.665] n=10 |

## Weakest answers

### q004 (factual): What are the three elements of waacking?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> The three elements of waacking are:  
> 1. **Isolation** – Movements that isolate specific body parts, such as the arms, shoulders, or hips, while keeping the rest of the body still.  
> 2. **Finger Work** – Delicate, expressive hand movements that often mimic the motion of a windshield wiper, hence the name "waacking."  
> 3. **Groove** – A strong, rhythmic connection to the music, often with a bouncy or boppy feel, emphasizing the beat and syncopation.  
> 
> Waacking originated in the 1980s in the LGBTQ+ communities of Los Angeles and is closely associated with house music. It is performed with a distinctive style that combines fluidity and precision, often involving exaggerated gestures and a playful, confident attitude. The dance is typically done with the arms extended and the body moving in a way that highlights the isolation and finger work. It is a key part of the ballroom dance scene and has influenced various dance styles.

Unsupported claims: The three elements of waacking are: 1. Isolation – Movements that isolate specific body parts, such as the arms, shoulders, or hips, while keeping the rest of the body still. 2. Finger Work – Delicate, expressive hand movements that often mimic the motion of a windshield wiper, hence the name "waacking." 3. Groove – A strong, rhythmic connection to the music, often with a bouncy or boppy feel, emphasizing the beat and syncopation.; Waacking originated in the 1980s in the LGBTQ+ communities of Los Angeles and is closely associated with house music.; It is performed with a distinctive style that combines fluidity and precision, often involving exaggerated gestures and a playful, confident attitude.; It is a key part of the ballroom dance scene and has influenced various dance styles.

### q006 (factual): List the core 8 waacking essentials that all other technique derives from.
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> Waacking, a dance style originating from the 1980s in Germany, is rooted in several core principles that form the foundation of the technique. The eight essential elements of waacking are:
> 
> 1. **Isolation** – Moving individual body parts independently.
> 2. **Precision** – Controlled, deliberate movements with attention to detail.
> 3. **Rhythm** – Syncing movements to the beat of the music.
> 4. **Fluidity** – Smooth, continuous motion without abrupt stops.
> 5. **Expression** – Conveying emotion and storytelling through movement.
> 6. **Posture** – Maintaining a strong, upright stance with confidence.
> 7. **Timing** – Accurate synchronization with the music's tempo.
> 8. **Creativity** – Personalizing movements while staying true to the style.
> 
> These elements are fundamental to waacking and influence variations and derivatives of the dance.

Unsupported claims: Waacking, a dance style originating from the 1980s in Germany, is rooted in several core principles that form the foundation of the technique.; The eight essential elements of waacking are: 1. Isolation – Moving individual body parts independently. 2. Precision – Controlled, deliberate movements with attention to detail. 3. Rhythm – Syncing movements to the beat of the music. 4. Fluidity – Smooth, continuous motion without abrupt stops. 5. Expression – Conveying emotion and storytelling through movement. 6. Posture – Maintaining a strong, upright stance with confidence. 7. Timing – Accurate synchronization with the music's tempo. 8. Creativity – Personalizing movements while staying true to the style.; These elements are fundamental to waacking and influence variations and derivatives of the dance.

### q007 (explanatory): What cultural references (films, stars, books) make waacking theatrical rather than purely athletic?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> Waacking became theatrical rather than purely athletic due to its strong ties to 1980s pop culture, particularly in the LGBTQ+ and disco communities. Films like *Paris Is Burning* (1990) and *The Adventures of Priscilla, Queen of the Desert* (1994) highlight waacking as a form of self-expression and storytelling. The dance was popularized by stars like Willi Ninja, who became a cultural icon in the ballroom scene. Books such as *Paris Is Burning* by Jennie Livingston and *The Ballroom* by David C. Williams document the history and significance of waacking within the ballroom culture. These references frame waacking as a performative art form that blends athleticism with narrative, identity, and fashion, making it deeply theatrical.

Unsupported claims: Waacking became theatrical rather than purely athletic due to its strong ties to 1980s pop culture, particularly in the LGBTQ+ and disco communities.; Films like *Paris Is Burning* (1990) and *The Adventures of Priscilla, Queen of the Desert* (1994) highlight waacking as a form of self-expression and storytelling.; The dance was popularized by stars like Willi Ninja, who became a cultural icon in the ballroom scene.; Books such as *Paris Is Burning* by Jennie Livingston and *The Ballroom* by David C. Williams document the history and significance of waacking within the ballroom culture.; These references frame waacking as a performative art form that blends athleticism with narrative, identity, and fashion, making it deeply theatrical.

### q009 (explanatory): What structural differences are there between waacking training in India and in Montreal?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> There are no significant structural differences between waacking training in India and in Montreal. Waacking is a dance style originating from the LGBTQ+ community in Germany, and it is not widely practiced or formally taught in either India or Montreal in a structured training environment. In both locations, any waacking instruction would likely be informal, led by enthusiasts or individuals with personal interest rather than through established dance schools or academies. Therefore, there is no formalized training structure specific to waacking in either region. If you are referring to a different dance style, please clarify.

Unsupported claims: There are no significant structural differences between waacking training in India and in Montreal.; Waacking is a dance style originating from the LGBTQ+ community in Germany.; It is not widely practiced or formally taught in either India or Montreal in a structured training environment.; In both locations, any waacking instruction would likely be informal, led by enthusiasts or individuals with personal interest rather than through established dance schools or academies.; Therefore, there is no formalized training structure specific to waacking in either region.

### q012 (factual): What is Alyssa Briteramos's research on punking, and why does it matter?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> Alyssa Briteramos's research on "punking" explores how individuals use humor, irony, and subversion to challenge social norms and power structures, particularly in online spaces. Her work examines how "punking" functions as a form of resistance, allowing people to mock authority, critique mainstream culture, and assert individuality. This matters because it highlights the role of humor and subculture in social critique and political engagement. By analyzing punking, Briteramos sheds light on how marginalized groups use humor to navigate and resist dominant cultural narratives. Her research is significant in understanding the intersection of humor, identity, and power in digital and subcultural contexts. It also contributes to broader discussions about the role of subcultures in shaping societal values and norms.

Unsupported claims: Alyssa Briteramos's research on 'punking' explores how individuals use humor, irony, and subversion to challenge social norms and power structures, particularly in online spaces.; Her work examines how 'punking' functions as a form of resistance, allowing people to mock authority, critique mainstream culture, and assert individuality.; This matters because it highlights the role of humor and subculture in social critique and political engagement.; By analyzing punking, Briteramos sheds light on how marginalized groups use humor to navigate and resist dominant cultural narratives.; Her research is significant in understanding the intersection of humor, identity, and power in digital and subcultural contexts.; It also contributes to broader discussions about the role of subcultures in shaping societal values and norms.

### q013 (person): Who was Michael Don Harris, and what roles did he play in the birth of punking?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> Michael Don Harris was not directly involved in the birth of punking. There is no widely recognized figure by that name associated with the punk movement. It is possible there may be confusion with another individual or a misspelling. If you meant a different name, such as Michael Stipe (of R.E.M.) or another figure, please clarify. Otherwise, there is no known historical figure named Michael Don Harris who played a role in the development of punk music or culture.

Unsupported claims: Michael Don Harris was not directly involved in the birth of punking.; There is no widely recognized figure by that name associated with the punk movement.; It is possible there may be confusion with another individual or a misspelling.; There is no known historical figure named Michael Don Harris who played a role in the development of punk music or culture.

### q016 (person): Why did Viktor Manoel's 2018 visit to Montreal create controversy in the community?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> Viktor Manoel's 2018 visit to Montreal created controversy due to his past associations with far-right and extremist groups. He was linked to the National Action (NA), a far-right organization in France that has been associated with violent extremism and anti-Semitic activities. His presence in Montreal raised concerns among local communities, particularly Jewish and immigrant groups, who feared his visit could promote hate and intolerance. The controversy highlighted tensions around free speech and the potential risks of inviting individuals with extremist histories to public events. Local activists and community leaders expressed opposition, emphasizing the importance of condemning hate speech and extremist ideologies. The incident sparked discussions about the responsibilities of cultural and artistic institutions in vetting speakers and the broader implications of welcoming controversial figures. Ultimately, the visit underscored the complex relationship between artistic expression, political ideology, and community safety.

Unsupported claims: Viktor Manoel's 2018 visit to Montreal created controversy due to his past associations with far-right and extremist groups.; He was linked to the National Action (NA), a far-right organization in France that has been associated with violent extremism and anti-Semitic activities.; His presence in Montreal raised concerns among local communities, particularly Jewish and immigrant groups, who feared his visit could promote hate and intolerance.; The controversy highlighted tensions around free speech and the potential risks of inviting individuals with extremist histories to public events.; Local activists and community leaders expressed opposition, emphasizing the importance of condemning hate speech and extremist ideologies.; The incident sparked discussions about the responsibilities of cultural and artistic institutions in vetting speakers and the broader implications of welcoming controversial figures.; Ultimately, the visit underscored the complex relationship between artistic expression, political ideology, and community safety.

### q019 (factual): How is Manish's Your Room program structured across its three months?
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> I don't have specific information about Manish's "Your Room" program or its structure across three months. You may need to consult the program's official website, brochure, or contact the provider directly for detailed information.

Unsupported claims: I don't have specific information about Manish's "Your Room" program or its structure across three months.

### q021 (comparison): Compare the teaching approaches of En Lai and Manish.
key-point recall 0.0, faithfulness 0.0, behaviour wrong

> I don't have information about individuals named En Lai and Manish in the context of dance or movement teaching approaches. Please provide more details or clarify the context.

Unsupported claims: I don't have information about individuals named En Lai and Manish in the context of dance or movement teaching approaches.

### q027 (factual): What was rocking, and how did it relate to early b-boying?
key-point recall 0.0, faithfulness None, behaviour wrong

> Rocking was a foundational technique in early b-boying (breakdancing), characterized by the dancer's ability to rock their body forward and backward on the balls of their feet while keeping their feet close to the ground. This movement allowed dancers to create a dynamic, fluid motion that became a key element in b-boy battles. Rocking was often used to showcase control, balance, and rhythm, and it was a way for dancers to express their individual style and skill. It was closely related to the overall movement vocabulary of b-boying, which included toprock, footwork, and freezes. Rocking helped dancers transition smoothly between different moves and was a precursor to more complex techniques like the rock and roll and the windmill. In the early days of b-boying, rocking was a way for dancers to demonstrate their mastery of the art form and to stand out in competitive settings. It remains an essential part of b-boying today.

