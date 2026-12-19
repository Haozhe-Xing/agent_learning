"""Offline regression for §6.4. No API keys, embedding model or database needed."""

import unittest
from unittest.mock import Mock

from hybrid_retrieval import DOCS, FixedResults, HybridRetriever


class HybridRetrievalTest(unittest.TestCase):
    def setUp(self):
        self.collection = Mock(wraps=FixedResults())
        self.embed = Mock(return_value=[1.0, 0.0])
        self.retriever = HybridRetriever(self.collection, self.embed)

    def test_common_hit_gets_both_signals_once(self):
        # get(): [specific, general]. query(): [general, specific].
        specific, general = self.retriever.retrieve("404")
        self.collection.get.assert_called_once_with(include=["documents"])
        self.collection.query.assert_called_once_with(
            query_embeddings=[[1.0, 0.0]], n_results=2,
            include=["documents", "distances"],
        )
        self.assertEqual(specific["id"], "kb:404")
        self.assertEqual(specific["document"], DOCS["kb:404"])
        self.assertAlmostEqual(specific["vector_score"], 0.8)
        self.assertEqual(specific["keyword_score"], 1.0)
        self.assertAlmostEqual(specific["combined_score"], 0.86)
        self.assertEqual(general["id"], "kb:http")
        self.assertEqual(general["keyword_score"], 0.0)
        self.assertAlmostEqual(general["combined_score"], 0.70)
        first, = self.retriever.retrieve("404", n=1, vector_weight=1)
        self.assertEqual(first["id"], "kb:http")

    def test_keep_keyword_only_candidate(self):
        self.collection.query.return_value = {
            "ids": [["kb:http"]], "documents": [[DOCS["kb:http"]]], "distances": [[0.0]]
        }
        _, specific = self.retriever.retrieve("404")
        self.assertEqual(specific["id"], "kb:404")
        self.assertEqual(specific["vector_score"], 0.0)
        self.assertAlmostEqual(specific["combined_score"], 0.30)

    def test_no_keyword_match(self):
        rows = self.retriever.retrieve("absent")
        self.assertEqual([row["keyword_score"] for row in rows], [0.0, 0.0])
        self.assertEqual(rows[0]["id"], "kb:http")

    def test_equal_text_does_not_merge_distinct_chunks(self):
        self.collection.get.return_value = {"ids": ["b", "a"], "documents": ["404", "404"]}
        self.collection.query.return_value = {
            "ids": [["a", "b"]], "documents": [["404", "404"]], "distances": [[0.2, 0.2]]
        }
        retriever = HybridRetriever(self.collection, self.embed)
        self.assertEqual([r["id"] for r in retriever.retrieve("404")], ["a", "b"])

    def test_detect_changed_hit(self):
        self.collection.query.return_value = {
            "ids": [["kb:404"]], "documents": [["new text"]], "distances": [[0.1]]
        }
        with self.assertRaisesRegex(ValueError, "rebuild"):
            self.retriever.retrieve("404")

    def test_empty_collection_skips_embedding(self):
        self.collection.get.return_value = {"ids": [], "documents": []}
        self.assertEqual(HybridRetriever(self.collection, self.embed).retrieve("404"), [])
        self.embed.assert_not_called()
        self.collection.query.assert_not_called()


if __name__ == "__main__":
    unittest.main()
