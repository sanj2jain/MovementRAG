# MovementRAG

A knowledge base on dance and movement: styles, history, theory, technique, the body and teaching.
Start with [Movement Overview](notes/philosophy/Movement%20Overview.md) for a map of every area.

## Layout

| Folder | What's in it |
|---|---|
| `notes/` | The knowledge base: 82 notes in 15 topic folders (below). This is the only folder the RAG reads. |
| `_rag/` | Chunking, ChromaDB loading, Wikipedia cache and the Q&A question set (`_rag/questions/`). See `_rag/README.md`. |
| `library/` | Reference books and documents (EPUBs, Word doc). Not chunked. |
| `_archive/original-vault/` | The original notes before the rewrite. Not chunked; safe to delete once you no longer need it. |

## Topic folders in `notes/`

| Folder | Notes |
|---|---|
| `waacking/` | Waacking and Punking, Viktor Manoel, En Lai, Manish, Michael Don Harris |
| `hip-hop-and-street/` | Hip-Hop Dance History and Technique, Street Styles and Competitive Scene, Street Dance Authenticity and Social Media, Hip-Hop Steps List, House Step List, Heels Dance, Big Dance Centre PDSP |
| `contemporary-and-modern/` | Contemporary and Modern Dance, Butoh, Postmodern, Expressionist and Experimental Dance, Contemporary Technique Class Notes |
| `jazz-and-ballet/` | Ballet and Jazz, Jazz Dance History |
| `indian-dance/` | Indian Classical Dance Overview, Indian Dance Forms, Kathak, Odissi, Mohiniattam, Classicization of Indian Dance, Ashtanayika Modern Relevance, Indian Folk Dances, Masks in Indian Dance-Drama, Sangeet Natak Akademi, Mohan Khokar, Ranjana Dave, Dance Festivals in India |
| `world-dance/` | Dance Styles of the World, African Dance Forms, African Spiritual Traditions, Asian Dance Forms, Capoeira, Latin American Dance Forms, Caribbean Dances, Danza de los Diablos |
| `theory-and-anthropology/` | Dance Theory and Anthropology, Dance Anthropology Methods, Why We Dance, The Technique Problem, Universal Dance Theory, Introduction to Dance Theory, History and Categorisation of Dance, Language of Dance, Dance Documentation, Labanotation as Dance Notation, Dance Research Topics and References, Notable Pioneers and Companies, Dance References |
| `body-and-training/` | Anatomy, Yoga and Conditioning, Anatomy Basics, Body Physiology Syllabus, Somatics, Breath in Movement, Dance Movement Therapy, Movement Training |
| `choreography-and-improvisation/` | Improvisation Tools, Choreography Philosophy, Parth Sethi |
| `musicality/` | Musicality for Dancers, Psytrance and Techno for Dancers |
| `performance-and-storytelling/` | Storytelling in Dance, Character Studies, Method Acting, Cabaret and Physical Theatre, Mansi Kumari, Aarman |
| `philosophy/` | Movement Overview, Movement Philosophy, Movement Lifestyle, Purpose and Intention in Dance, Language of the Self, The Infinite Artiste, Ragini Bhajanka |
| `pedagogy/` | Teaching Dance to Children, Professional Dance Training Programs, Mentoring in Art, BA Dance University Curriculum |
| `arts-movements/` | Artistic Revolutions (incl. Fluxus), French Surrealism |

## Conventions

- Each note starts with front matter (`tags`, `updated`) and a one-paragraph introduction.
- Notes are written in a neutral, informational voice. Teachers' and pioneers' words are kept as attributed quotes.
- Links use Obsidian `[[Note Title]]` syntax.
- After editing notes, rebuild the RAG: `python3 _rag/build_chunks.py && python3 _rag/load_chroma.py`.
