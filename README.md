# Week 03 – Semantic Document Search Engine

## What this project does
This is a reproducible, offline-first search engine for **eight fictional workshops**. It indexes title, category and description text, retains date and stable record ID as metadata, returns the top three records with cosine scores, supports upsert and delete, and handles empty/zero-overlap queries.

The required baseline is a lightweight lexical vector index implemented with Python `Counter` objects. It is intentionally separate from the optional learned-embedding extension.

## Folder contents
- `search_engine.py` – lexical search, six example queries, stable-ID update and delete demo.
- `data/workshops.json` – eight synthetic workshop records.
- `test_search_engine.py` – automated tests for metadata, ranking, upsert, delete and zero-vector handling.
- `evaluation.csv` – actual test outcomes from the local test run.
- `learned_search_optional.py` – optional Sentence Transformers extension; it saves vectors separately in `learned_index.npz`.
- `requirements.txt` – baseline (no third-party packages).
- `requirements-optional.txt` – packages for the learned extension.
- `sample_output.txt`, `test_output.txt` – recorded runs.

## Setup and exact execution commands
Python 3.10+ is recommended.

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python search_engine.py
python -m unittest -v
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python search_engine.py
python -m unittest -v
```

The baseline runs offline in lexical mode with no packages to install and no API key.

To run the optional extension:
```bash
python -m pip install -r requirements-optional.txt
python learned_search_optional.py
```
The first optional run downloads the selected model and therefore needs internet access. The model identifier is recorded in the saved index metadata. Do not combine its dense vectors with the lexical `Counter` vectors.

## Six query cases
The baseline script executes these six cases and prints the top three IDs, scores and titles:
1. Exact: `Python for Data Analysis`
2. Paraphrase / synonym-like: `analyzing information with Python`
3. Misspelling: `neurel network image clasification`
4. Out of domain: `best places to eat pizza`
5. Rare course code: `VEC-204`
6. Related concept: `deploy a web service in containers`

Interpretation: exact words and the rare code should work well lexically. A paraphrase may score poorly if it uses different words (for example, “photos” versus “images”, or “protect” versus “cybersecurity”). Basic token matching does not understand meaning, spelling errors, or word morphology. The optional learned model can match paraphrases better, but may be less reliable for exact identifiers such as `VEC-204`.

## Mini-lab explanations

### 1. Lexical match versus semantic paraphrase
Two ways of asking for the image recognition workshop (WS002):

| Query | Expected semantic match | Actual lexical top result | Score |
|---|---|---|---|
| identify objects and classify images | WS002 | WS002 | 0.4663 |
| recognize things in photos | WS002 | WS003 (wrong) | 0.0913 |

The first reuses words from the description. The second means the same but uses different words, so lexical matching fails and only an incidental word links it to the Docker workshop. A learned embedding would be expected to rank WS002 for both (not verified here).

### 2. Two-dimensional vector sketch
Use three illustrative vectors:
- A = (1, 0)
- B = (1, 1)
- C = (0, 1)

A and B have cosine similarity `1 / √2 ≈ 0.7071`; A and C have cosine similarity `0`. Euclidean distances from A are:
- distance(A, B) = `√((1-1)² + (0-1)²) = 1`
- distance(A, C) = `√((1-0)² + (0-1)²) = √2 ≈ 1.4142`

```text
 y
 1 | C(0,1)    B(1,1)
   |         /  |
   |   45°  /   | distance 1
   |      /     |
 0 +----------- A(1,0)  -- x
```

So B is closer to A by both cosine similarity and Euclidean distance in this example. Cosine focuses on direction; Euclidean distance also considers magnitude.

### 3. Required cosine calculations
For `a=(1,0)` and `b=(1,1)`:
`cos(a,b) = (1×1 + 0×1) / (1 × √2) = 1/√2 ≈ 0.7071`

For `a=(1,0)` and `c=(0,1)`:
`cos(a,c) = (1×0 + 0×1) / (1 × 1) = 0`

### 4. Embedding indexing/query pseudocode
```text
selected_model = configured_embedding_model
index_metadata = {model_id: selected_model, dimension: model.dimension}

for each workshop:
    text = title + category + description
    vector = selected_model.embed(text)
    vector_store.upsert(id=workshop.id, vector=vector,
                        metadata={title, category, date})
save(index, index_metadata)

query_vector = selected_model.embed(user_query)
assert query_model_id == index_metadata.model_id
results = vector_store.search(query_vector, top_k=3)
```
For OpenAI or Gemini, select a documented embedding model supported by the chosen account/API, record its exact model identifier and vector dimension, and use the same model for both indexing and querying. Keep provider credentials in environment variables; never commit `.env`.

### 5. Semantic matching: relevant and unrelated queries

| Query | Type | Highest result | Score | Displayed (threshold 0.15)? |
|---|---|---|---|---|
| recognize objects in photographs | relevant | WS002 | 0.1043 | No |
| run applications in isolated containers | relevant | WS003 | 0.2449 | Yes |
| find nearest neighbors in vector space | relevant | WS007 | 0.2070 | Yes |
| pizza restaurants near me | unrelated | all zero (WS001 listed first by ID) | 0.0000 | No |

The first query ranks the right workshop first but the threshold hides it. The threshold is illustrative and not calibrated.

### 6. Vector database fields
**Metadata:** `id`, `title`, `category`, `date` (filtering, display and stable identity).  
**Vector content:** combined `title + category + description` text (meaning used for similarity).  
The original description can also be retained as a document field for display. Do not embed IDs or dates unless they are intentionally part of the search meaning.

### 7. Insert, replace, query, delete lifecycle

| Step | Index size | Result |
|---|---|---|
| Start | 8 | original records |
| Insert WS009 | 9 | added |
| Insert WS010 | 10 | added |
| Replace WS010 | 10 | "autonomous drone missions" returns WS010 first |
| Delete WS010 | 9 | same query no longer returns WS010 |
| Delete WS006 | 8 | "cybersecurity digital threats" no longer returns WS006 |

Exact scores are in `sample_output.txt`.

### 8. FAISS, ChromaDB and Pinecone
| Tool | 30-record offline project | Much larger hosted application | Migration condition |
|---|---|---|---|
| FAISS | Excellent lightweight local similarity index; application manages metadata and persistence | Can scale to large local/distributed deployments, but infrastructure and filtering are your responsibility | Move when metadata filtering, persistence, access control or operations become costly |
| ChromaDB | Convenient local persistent vector database with document/metadata support | Can be deployed as a service; evaluate operational and scaling requirements | Move when multi-user production requirements or managed operations exceed the local setup |
| Pinecone | Usually unnecessary for a tiny offline exercise; hosted service requires network and credentials | Managed vector database suited to hosted applications and operational scaling | Adopt when hosted availability, managed scaling and team operations justify service cost |

## Key observations
1. Shared words drive the ranking: the exact title and the course code `VEC-204` retrieve the right record.
2. The misspelled query still finds WS002 only because "network" and "image" are spelled correctly.
3. A fixed threshold can hide a correct answer (WS002 at 0.1043 for "recognize objects in photographs").

## Known limitations
- Records with a score of 0 can still appear in the top three when the best result passes the threshold.
- The baseline is lexical, not truly semantic: it does not understand synonyms, paraphrases or misspellings.
- Scores are cosine similarities over raw token counts, not calibrated probabilities.
- No stemming, stop-word removal, typo correction or relevance threshold tuning is included.
- The learned extension is optional and requires a model download. Its dense vectors are stored separately from the lexical index.
- The sample data is fictional and small; results do not establish production search quality.

## Reproducibility and safety
All sample records are synthetic. No private data, credentials, model caches or virtual environment should be committed. Add `.venv/`, `.env`, `__pycache__/`, `*.pyc`, and `learned_index.npz` to `.gitignore` before pushing.
