"""Offline workshop search using token-count (Counter-style) vectors and cosine similarity."""
from __future__ import annotations
import json
import math
import re
from collections import Counter
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "workshops.json"

def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())

def vectorize(text: str) -> Counter:
    return Counter(tokenize(text))

def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(value * b.get(term, 0) for term, value in a.items())
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

class WorkshopSearch:
    def __init__(self, records: list[dict]):
        self.records: dict[str, dict] = {}
        self.index: dict[str, Counter] = {}
        for record in records:
            self.upsert(record)

    @classmethod
    def from_json(cls, path: Path = DATA_PATH):
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def upsert(self, record: dict) -> None:
        required = {"id", "title", "category", "date", "description"}
        missing = required - record.keys()
        if missing:
            raise ValueError(f"Missing fields: {sorted(missing)}")
        stable_id = record["id"]
        self.records[stable_id] = dict(record)
        searchable = " ".join([record["title"], record["category"], record["description"]])
        self.index[stable_id] = vectorize(searchable)

    def delete(self, stable_id: str) -> bool:
        existed = stable_id in self.records
        self.records.pop(stable_id, None)
        self.index.pop(stable_id, None)
        return existed

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float, dict]]:
        query_vector = vectorize(query)
        if not query_vector:
            return []
        results = []
        for stable_id, record_vector in self.index.items():
            score = cosine(query_vector, record_vector)
            results.append((stable_id, score, self.records[stable_id]))
        results.sort(key=lambda item: (-item[1], item[0]))
        return results[:top_k]

def print_results(engine: WorkshopSearch, query: str) -> None:
    print(f"\nQuery: {query}")
    results = engine.search(query, 3)
    if not results or results[0][1] < 0.15:
        print("No result displayed: top score is below the illustrative relevance threshold (0.15).")
        if results:
            top_id, top_score, top_record = results[0]
            print(f"Highest candidate: {top_id} | {top_score:.4f} | {top_record['title']}")
        return
    for record_id, score, record in results:
        print(f"{record_id} | {score:.4f} | {record['title']}")

def main():
    engine = WorkshopSearch.from_json()
    print(f"Loaded {len(engine.records)} workshops.")
    queries = [
        "Python for Data Analysis",                 # exact
        "analyzing information with Python",       # paraphrase / synonym-like
        "neurel network image clasification",      # misspelling
        "best places to eat pizza",                # out of domain
        "VEC-204",                                  # rare course code
        "deploy a web service in containers"       # related concept
    ]
    for query in queries:
        print_results(engine, query)

    print("\n--- Relevant, unrelated and paraphrase checks ---")
    for query in [
        "recognize objects in photographs",
        "run applications in isolated containers",
        "find nearest neighbors in vector space",
        "pizza restaurants near me",
        "identify objects and classify images",     # paraphrase A
        "recognize things in photos",               # paraphrase B
    ]:
        print_results(engine, query)

    lifecycle_demo(engine)

def show(engine: WorkshopSearch, query: str) -> None:
    rows = [(rid, round(score, 4)) for rid, score, _ in engine.search(query, 3)]
    print(f"Query '{query}': {rows}")

def lifecycle_demo(engine: WorkshopSearch) -> None:
    print("\n--- Insert, replace, query, delete ---")
    print("Starting index size:", len(engine.index))
    first = {"id": "WS009", "title": "Git Collaboration Basics", "category": "Software Engineering",
             "date": "2027-04-05", "description": "Branching, merging and pull requests for teams."}
    second = {"id": "WS010", "title": "Intro to Robotics", "category": "Robotics",
              "date": "2027-04-12", "description": "Program sensors and motors on a small robot."}
    for record in (first, second):
        engine.upsert(record)
        print(f"Inserted {record['id']}, index size: {len(engine.index)}")

    engine.upsert({**second, "title": "Drone Flight Programming",
                   "description": "Plan autonomous drone missions and read flight telemetry."})
    print(f"Replaced WS010, index size: {len(engine.index)}")
    show(engine, "autonomous drone missions")

    print("Deleted WS010:", engine.delete("WS010"), "| index size:", len(engine.index))
    show(engine, "autonomous drone missions")

    print("\n--- Delete an original record ---")
    show(engine, "cybersecurity digital threats")
    print("Deleted WS006:", engine.delete("WS006"), "| index size:", len(engine.index))
    show(engine, "cybersecurity digital threats")

if __name__ == "__main__":
    main()
