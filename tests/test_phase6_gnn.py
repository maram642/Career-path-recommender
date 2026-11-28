import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.gnn.graph_data import (  # noqa: E402
    GraphProtocol,
    build_pyg_data,
    load_graph_tables,
    split_positive_edges,
)
from src.gnn.models import GraphSAGELinkPredictor, RGCNLinkPredictor  # noqa: E402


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
