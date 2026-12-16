"""Optional learned-vector extension. Install sentence-transformers separately.
Vectors produced here are kept separate from search_engine.py's lexical Counter index.
"""
from pathlib import Path
import json
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DATA = Path(__file__).parent / "data" / "workshops.json"

def build_index():
    records = json.loads(DATA.read_text(encoding="utf-8"))
    model = SentenceTransformer(MODEL_ID)
    texts = [f"{r['title']}. {r['category']}. {r['description']}" for r in records]
    vectors = model.encode(texts, normalize_embeddings=True)
    # Store model identity with vectors so incompatible embeddings are not mixed.
    metadata = {"model_id": MODEL_ID, "record_ids": [r["id"] for r in records]}
    np.savez_compressed(Path(__file__).parent / "learned_index.npz",
                        vectors=vectors, metadata=json.dumps(metadata))
    return model, records, vectors

def query(text, model, records, vectors, top_k=3):
    q = model.encode([text], normalize_embeddings=True)[0]
    scores = vectors @ q
    order = np.argsort(-scores)[:top_k]
    return [(records[i]["id"], float(scores[i]), records[i]["title"]) for i in order]

if __name__ == "__main__":
    model, records, vectors = build_index()
    for q in ["ways to recognize objects in photos", "VEC-204", "where can I get pizza"]:
        print("\n", q)
        for row in query(q, model, records, vectors):
            print(row)
