import sys
import unittest
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.gnn.graph_data import (  # noqa: E402
    GraphProtocol,
    build_pyg_data,
    load_graph_tables,
    sample_negative_pairs,
    split_positive_edges,
)
from src.gnn.models import GraphSAGELinkPredictor, RGCNLinkPredictor  # noqa: E402
from src.data.ranking_candidates import build_ranking_candidates  # noqa: E402
from src.data.classical_ml_baselines import (  # noqa: E402
    sample_negative_pairs as sample_classical_negative_pairs,
)
from src.gnn.phase7_evaluation import ranking_metrics_for_frame  # noqa: E402


class Phase6GNNTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = load_graph_tables(ROOT)
        cls.protocol = GraphProtocol(seed=42)
        cls.splits = split_positive_edges(cls.frames["occupation_skill"], cls.protocol)
        cls.data, cls.ranges, cls.offsets = build_pyg_data(
            cls.frames,
            cls.splits["train"],
        )

    def test_graph_loading_and_mapping_ranges(self):
        self.assertEqual(self.data.num_nodes, sum(len(frame) for frame in [
            self.frames["jobs"],
            self.frames["occupations"],
            self.frames["skills"],
        ]))
        self.assertGreater(self.data.num_edges, 0)
        self.assertEqual(set(self.data.edge_type.tolist()), {0, 1, 2, 3, 4, 5})
        self.assertEqual(self.data.num_node_features, 70)

    def test_positive_splits_do_not_overlap(self):
        pairs = {
            name: set(zip(frame["source_id"], frame["target_id"]))
            for name, frame in self.splits.items()
        }
        self.assertTrue(pairs["train"].isdisjoint(pairs["validation"]))
        self.assertTrue(pairs["train"].isdisjoint(pairs["test"]))
        self.assertTrue(pairs["validation"].isdisjoint(pairs["test"]))

    def test_ranking_candidates_have_exact_unique_negatives(self):
        occupation_nodes = pd.DataFrame(
            {"occupation_uri": ["occ-a"], "occupation_idx": ["0"]}
        )
        skill_nodes = pd.DataFrame(
            {
                "skill_uri": ["s1", "s2", "s3", "s4", "s5", "s6"],
                "skill_idx": ["0", "1", "2", "3", "4", "5"],
            }
        )
        positives = pd.DataFrame(
            {
                "source_id": ["occ-a", "occ-a"],
                "target_id": ["s1", "s2"],
            }
        )
        candidates = build_ranking_candidates(
            positives,
            {("occ-a", "s1"), ("occ-a", "s2")},
            occupation_nodes,
            skill_nodes,
            negatives_per_positive=2,
            seed=12,
        )
        negatives = candidates.loc[candidates["label"].eq(0)]
        self.assertEqual(len(negatives), 4)
        self.assertEqual(negatives["target_uri"].nunique(), 4)
        self.assertTrue(
            set(zip(negatives["source_uri"], negatives["target_uri"])).isdisjoint(
                {("occ-a", "s1"), ("occ-a", "s2")}
            )
        )

    def test_ranking_candidates_exclude_training_and_validation_negatives(self):
        occupation_nodes = pd.DataFrame(
            {"occupation_uri": ["occ-a"], "occupation_idx": ["0"]}
        )
        skill_nodes = pd.DataFrame(
            {
                "skill_uri": ["s1", "s2", "s3", "s4", "s5", "s6"],
                "skill_idx": ["0", "1", "2", "3", "4", "5"],
            }
        )
        positives = pd.DataFrame(
            {"source_id": ["occ-a"], "target_id": ["s1"]}
        )
        candidates = build_ranking_candidates(
            positives,
            {("occ-a", "s1")},
            occupation_nodes,
            skill_nodes,
            negatives_per_positive=1,
            seed=12,
            excluded_pairs={("occ-a", "s2")},
        )
        negatives = candidates.loc[candidates["label"].eq(0)]
        self.assertEqual(len(negatives), 1)
        self.assertNotEqual(negatives.iloc[0]["target_uri"], "s2")

    def test_binary_negative_splits_are_disjoint(self):
        occupations = pd.DataFrame(
            {
                "occupation_uri": ["occ-a", "occ-b"],
                "occupation_idx": ["0", "1"],
            }
        )
        skills = pd.DataFrame(
            {
                "skill_uri": ["s1", "s2", "s3", "s4", "s5"],
                "skill_idx": ["0", "1", "2", "3", "4"],
            }
        )
        positive_splits = {
            "train": pd.DataFrame({"source_id": ["occ-a"], "target_id": ["s1"]}),
            "validation": pd.DataFrame({"source_id": ["occ-a"], "target_id": ["s2"]}),
            "test": pd.DataFrame({"source_id": ["occ-b"], "target_id": ["s3"]}),
        }
        negatives = sample_negative_pairs(
            occupations,
            skills,
            positive_splits,
            GraphProtocol(negatives_per_positive=1, seed=7),
        )
        split_pairs = {
            name: set(zip(frame["source_id"], frame["target_id"]))
            for name, frame in negatives.items()
        }
        self.assertTrue(split_pairs["train"].isdisjoint(split_pairs["validation"]))
        self.assertTrue(split_pairs["train"].isdisjoint(split_pairs["test"]))
        self.assertTrue(split_pairs["validation"].isdisjoint(split_pairs["test"]))

        classical_negatives = sample_classical_negative_pairs(
            occupations,
            skills,
            positive_splits,
            count_per_positive=1,
            seed=7,
        )
        classical_pairs = {
            name: set(zip(frame["source_id"], frame["target_id"]))
            for name, frame in classical_negatives.items()
        }
        self.assertEqual(split_pairs, classical_pairs)
        self.assertTrue(classical_pairs["train"].isdisjoint(classical_pairs["validation"]))
        self.assertTrue(classical_pairs["train"].isdisjoint(classical_pairs["test"]))
        self.assertTrue(
            classical_pairs["validation"].isdisjoint(classical_pairs["test"])
        )

    def test_ndcg_uses_all_relevant_candidates_for_ideal_ranking(self):
        ranking_frame = pd.DataFrame(
            {
                "source_uri": ["occ-a"] * 4,
                "target_uri": ["s1", "s2", "s3", "s4"],
                "label": [1, 0, 0, 1],
                "score": [0.9, 0.8, 0.7, 0.1],
            }
        )
        metrics, _ = ranking_metrics_for_frame(ranking_frame, k_values=(3,))
        expected = 1.0 / (1.0 + 1.0 / torch.log2(torch.tensor(3.0)).item())
        self.assertAlmostEqual(metrics["NDCG@3"], expected)

    def test_graphsage_forward_pass(self):
        model = GraphSAGELinkPredictor(self.data.num_node_features)
        tiny_x = torch.randn(20, self.data.num_node_features)
        tiny_edge = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        source = torch.tensor([0, 1])
        target = torch.tensor([10, 11])
        output = model(tiny_x, tiny_edge, source, target)
        self.assertEqual(output.shape, torch.Size([2]))
        self.assertTrue(torch.isfinite(output).all())

    def test_rgcn_forward_pass(self):
        model = RGCNLinkPredictor(self.data.num_node_features, 6)
        tiny_x = torch.randn(20, self.data.num_node_features)
        tiny_edge = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        tiny_types = torch.tensor([0, 2, 5], dtype=torch.long)
        source = torch.tensor([0, 1])
        target = torch.tensor([10, 11])
        output = model(
            tiny_x,
            tiny_edge,
            tiny_types,
            source,
            target,
        )
        self.assertEqual(output.shape, torch.Size([2]))
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
