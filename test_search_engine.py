import unittest
from search_engine import WorkshopSearch, DATA_PATH
import json

class SearchEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = WorkshopSearch.from_json()

    def test_eight_records_have_metadata(self):
        self.assertEqual(len(self.engine.records), 8)
        for record in self.engine.records.values():
            for field in ("id", "title", "category", "date", "description"):
                self.assertIn(field, record)

    def test_search_returns_ordered_scores(self):
        results = self.engine.search("Python data analysis", 3)
        self.assertEqual(results[0][0], "WS001")
        scores = [item[1] for item in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_upsert_replaces_stable_id(self):
        self.engine.upsert({"id":"WS001","title":"Python Data Pipelines","category":"Data Science","date":"2027-04-01","description":"Build data workflows."})
        self.assertEqual(len(self.engine.records), 8)
        self.assertEqual(self.engine.records["WS001"]["title"], "Python Data Pipelines")
        self.assertEqual(self.engine.search("data pipelines", 1)[0][0], "WS001")

    def test_delete_removes_record_and_vector(self):
        self.assertTrue(self.engine.delete("WS006"))
        self.assertNotIn("WS006", self.engine.records)
        self.assertNotIn("WS006", self.engine.index)
        self.assertFalse(self.engine.delete("WS006"))

    def test_deleted_record_not_returned_by_query(self):
        query = "cybersecurity digital threats"
        self.assertEqual(self.engine.search(query, 1)[0][0], "WS006")
        self.engine.delete("WS006")
        ids = [rid for rid, _, _ in self.engine.search(query, 8)]
        self.assertNotIn("WS006", ids)

    def test_empty_and_zero_overlap_queries(self):
        self.assertEqual(self.engine.search("!!!", 3), [])
        results = self.engine.search("unrelatedwordxyz", 3)
        self.assertTrue(all(score == 0.0 for _, score, _ in results))

if __name__ == "__main__":
    unittest.main()
