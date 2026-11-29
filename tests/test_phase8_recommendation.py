import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.recommendation.candidate_generator import generate_candidates
from src.recommendation.engine import CareerRecommendationEngine
from src.recommendation.profile_processor import process_skill_profile


class Phase8RecommendationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = CareerRecommendationEngine(ROOT)

    def test_empty_profile_returns_ranked_recommendations(self):
        result = self.engine.recommend([], "technical director", top_k=5)
        self.assertEqual(result["occupation_match"]["status"], "matched")
        self.assertEqual(len(result["recommendations"]), 5)
        scores = [item["model_score"] for item in result["recommendations"]]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(
            len({item["skill_uri"] for item in result["recommendations"]}),
            len(result["recommendations"]),
        )

    def test_existing_skills_are_not_recommended(self):
        result = self.engine.recommend(
            ["theatre techniques", "organise rehearsals"],
            "technical director",
            top_k=10,
        )
        returned = {item["skill_uri"] for item in result["recommendations"]}
        existing = {
            row["esco_uri"]
            for row in result["matched_skills"]
        }
        self.assertTrue(returned.isdisjoint(existing))

    def test_unknown_profile_and_occupation_are_reported(self):
        result = self.engine.recommend(
            ["totally unknown skill xyz"],
            "totally unknown occupation xyz",
            top_k=5,
        )
        self.assertIn(
            result["occupation_match"]["status"],
            {"unmatched", "ambiguous"},
        )
        self.assertEqual(result["recommendations"], [])
        self.assertEqual(len(result["unmatched_skills"]), 1)

    def test_candidates_include_skills_without_known_occupation_edges(self):
        occupation_uri = self.engine.frames["occupations"].loc[
            self.engine.frames["occupations"]["preferred_label"].eq("technical director"),
            "occupation_uri",
        ].iloc[0]
        relations = self.engine.frames["occupation_skill"]
        skill_nodes = self.engine.frames["skills"]
        linked_skill_uris = set(
            relations.loc[relations["source_id"].eq(occupation_uri), "target_id"]
        )
        candidates = generate_candidates(skill_nodes, set())
        self.assertEqual(len(candidates), len(skill_nodes))
        self.assertTrue(
            set(candidates["skill_uri"]).difference(linked_skill_uris)
        )

    def test_top_k_rejects_fractional_and_negative_values(self):
        for top_k in (-1, 1.5, True):
            with self.subTest(top_k=top_k):
                with self.assertRaises(ValueError):
                    self.engine.recommend([], "technical director", top_k=top_k)

    def test_duplicate_and_unknown_skills_are_separated(self):
        matched, unmatched = process_skill_profile(
            ["customer service", "Customer Service", "unknown abc123"],
            self.engine.frames["skills"],
        )
        self.assertLessEqual(len(matched), 1)
        self.assertEqual(len(unmatched), 1)


if __name__ == "__main__":
    unittest.main()
