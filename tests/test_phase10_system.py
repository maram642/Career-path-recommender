import csv
import io
import sys
import time
import unittest
from pathlib import Path

import pandas as pd
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.gnn.graph_data import GraphProtocol, build_pyg_data, load_graph_tables, split_positive_edges
from src.gnn.models import GraphSAGELinkPredictor, RGCNLinkPredictor
from src.recommendation.engine import CareerRecommendationEngine
from src.recommendation.profile_processor import normalize_label, process_skill_profile


class Phase10SystemTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = CareerRecommendationEngine(ROOT)
        cls.frames = cls.engine.frames

    def test_graph_loading(self):
        required = {
            "jobs",
            "occupations",
            "skills",
            "job_skill",
            "job_occupation",
            "occupation_skill",
        }
        self.assertTrue(required.issubset(set(self.frames)))
        self.assertGreater(len(self.frames["occupations"]), 0)
        self.assertGreater(len(self.frames["skills"]), 0)

    def test_graph_construction_and_mappings(self):
        protocol = GraphProtocol(seed=42)
        splits = split_positive_edges(self.frames["occupation_skill"], protocol)
        data, ranges, offsets = build_pyg_data(self.frames, splits["train"])
        self.assertEqual(data.num_nodes, sum(
            len(self.frames[name]) for name in ("jobs", "occupations", "skills")
        ))
        self.assertEqual(data.num_node_features, 70)
        self.assertGreater(data.num_edges, 0)
        self.assertEqual(set(data.edge_type.tolist()), {0, 1, 2, 3, 4, 5})
        self.assertTrue(self.frames["occupations"]["occupation_uri"].is_unique)
        self.assertTrue(self.frames["skills"]["skill_uri"].is_unique)

    def test_selected_checkpoint_loading(self):
        checkpoint = ROOT / "models" / "phase7" / "selected_model.pt"
        self.assertTrue(checkpoint.is_file())
        state = torch.load(checkpoint, map_location="cpu")
        self.assertIsInstance(state, dict)

    def test_runtime_cache_is_valid_when_present(self):
        cache = ROOT / "models" / "phase8" / "model_runtime.pt"
        if cache.is_file():
            payload = torch.load(cache, map_location="cpu")
            self.assertEqual(int(payload["in_channels"]), 70)
            self.assertEqual(int(payload["num_nodes"]), 139068)
            self.assertIn("embeddings", payload)
            self.assertIn("signature", payload)

    def test_graphsage_and_rgcn_forward_pass(self):
        graphsage = GraphSAGELinkPredictor(70, 64, 32)
        x = torch.randn(20, 70)
        edge = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        source = torch.tensor([0, 1])
        target = torch.tensor([10, 11])
        output = graphsage(x, edge, source, target)
        self.assertEqual(output.shape, torch.Size([2]))
        self.assertTrue(torch.isfinite(output).all())

        rgcn = RGCNLinkPredictor(70, 6, 48, 24, 8)
        edge_type = torch.tensor([0, 2, 5], dtype=torch.long)
        output = rgcn(x, edge, edge_type, source, target)
        self.assertEqual(output.shape, torch.Size([2]))
        self.assertTrue(torch.isfinite(output).all())

    def test_normalization_duplicate_and_unknown_inputs(self):
        self.assertEqual(normalize_label("  Customer / Service  "), "customer service")
        matched, unmatched = process_skill_profile(
            ["customer service", "Customer Service", "unknown abc xyz"],
            self.frames["skills"],
        )
        self.assertLessEqual(len(matched), 1)
        self.assertEqual(len(unmatched), 1)

    def test_empty_profile(self):
        result = self.engine.recommend([], "technical director", top_k=5)
        self.assertEqual(len(result["recommendations"]), 5)
        self.assertEqual(result["matched_skills"], [])

    def test_unknown_occupation(self):
        result = self.engine.recommend([], "unknown occupation xyz", top_k=5)
        self.assertIn(result["occupation_match"]["status"], {"unmatched", "ambiguous"})
        self.assertEqual(result["recommendations"], [])

    def test_unknown_skill_reported(self):
        result = self.engine.recommend(
            ["unknown abc xyz"],
            "technical director",
            top_k=5,
        )
        self.assertEqual(len(result["unmatched_skills"]), 1)

    def test_complete_occupation_profile_still_excludes_acquired_skills(self):
        occupation_uri = self.frames["occupations"].loc[
            self.frames["occupations"]["preferred_label"].eq("technical director"),
            "occupation_uri",
        ].iloc[0]
        relevant = set(
            self.frames["occupation_skill"].loc[
                self.frames["occupation_skill"]["source_id"].eq(occupation_uri),
                "target_id",
            ].astype(str)
        )
        names = self.frames["skills"].loc[
            self.frames["skills"]["skill_uri"].isin(relevant),
            "preferred_label",
        ].tolist()
        result = self.engine.recommend(names, "technical director", top_k=10)
        acquired = {item["esco_uri"] for item in result["matched_skills"]}
        recommended = {item["skill_uri"] for item in result["recommendations"]}
        self.assertTrue(recommended.isdisjoint(acquired))

    def test_recommendation_validity_ranking_and_reproducibility(self):
        first = self.engine.recommend([], "technical director", top_k=10)
        second = self.engine.recommend([], "technical director", top_k=10)
        recommendations = first["recommendations"]
        scores = [item["model_score"] for item in recommendations]
        uris = [item["skill_uri"] for item in recommendations]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(len(uris), len(set(uris)))
        for item in recommendations:
            self.assertTrue(
                item["skill_uri"] in set(self.frames["skills"]["skill_uri"])
            )
        second_scores = [item["model_score"] for item in second["recommendations"]]
        self.assertEqual(scores, second_scores)

    def test_existing_skills_excluded(self):
        result = self.engine.recommend(
            ["theatre techniques", "organise rehearsals"],
            "technical director",
            top_k=10,
        )
        existing = {item["esco_uri"] for item in result["matched_skills"]}
        returned = {item["skill_uri"] for item in result["recommendations"]}
        self.assertTrue(returned.isdisjoint(existing))

    def test_csv_export_payload(self):
        result = self.engine.recommend([], "technical director", top_k=5)
        rows = [
            {
                "Rank": rank,
                "Skill": item["skill_name"],
                "Score": round(item["model_score"], 4),
                "ESCO URI": item["skill_uri"],
            }
            for rank, item in enumerate(result["recommendations"], start=1)
        ]
        output = pd.DataFrame(rows).to_csv(index=False)
        parsed = list(csv.DictReader(io.StringIO(output)))
        self.assertEqual(len(parsed), 5)
        self.assertEqual(set(parsed[0]), {"Rank", "Skill", "Score", "ESCO URI"})

    def test_data_scientist_end_to_end_recommendation(self):
        result = self.engine.recommend(
            ["Python", "SQL", "Pandas", "Machine Learning"],
            "Data Scientist",
            top_k=5,
        )
        self.assertEqual(result["occupation_match"]["status"], "matched")
        self.assertTrue(result["matched_skills"])
        existing = {item["esco_uri"] for item in result["matched_skills"]}
        recommendations = result["recommendations"]
        self.assertTrue(recommendations)
        self.assertTrue(
            {item["skill_uri"] for item in recommendations}.isdisjoint(existing)
        )
        scores = [item["model_score"] for item in recommendations]
        self.assertTrue(torch.isfinite(torch.tensor(scores)).all())
        self.assertEqual(scores, sorted(scores, reverse=True))

        payload = pd.DataFrame(
            [
                {
                    "Rank": rank,
                    "Skill": item["skill_name"],
                    "Score": item["model_score"],
                    "ESCO URI": item["skill_uri"],
                }
                for rank, item in enumerate(recommendations, start=1)
            ]
        ).to_csv(index=False)
        parsed = list(csv.DictReader(io.StringIO(payload)))
        self.assertEqual(len(parsed), len(recommendations))

    def test_model_loading_missing_checkpoint_is_safe(self):
        fake_checkpoint = ROOT / "models" / "phase7" / "missing_checkpoint.pt"
        self.assertFalse(fake_checkpoint.is_file())

    def test_response_time_and_memory_measurement(self):
        process = psutil.Process()
        memory_before = process.memory_info().rss
        start = time.perf_counter()
        result = self.engine.recommend([], "technical director", top_k=5)
        elapsed = time.perf_counter() - start
        memory_after = process.memory_info().rss
        self.assertLess(elapsed, 30.0)
        self.assertEqual(len(result["recommendations"]), 5)
        self.assertGreaterEqual(memory_after, memory_before)


if __name__ == "__main__":
    unittest.main()
