"""Recommendation inference for a trained GraphSAGE or R-GCN model."""

from __future__ import annotations

from pathlib import Path

import torch

from src.gnn.models import GraphSAGELinkPredictor, RGCNLinkPredictor


def recommend_missing_skills(
    model: torch.nn.Module,
    data,
    occupation_idx: int,
    existing_skill_indices: list[int],
    skill_indices: list[int],
    occupation_offset: int,
    skill_offset: int,
    top_k: int = 10,
    edge_type_model: bool = False,
) -> list[tuple[int, float]]:
    """Exclude existing skills and rank all remaining ESCO skill candidates."""
    model.eval()
    if edge_type_model:
        embeddings = model.encode(data.x, data.edge_index, data.edge_type)
    else:
        embeddings = model.encode(data.x, data.edge_index)
    existing = set(existing_skill_indices)
    candidates = [skill_idx for skill_idx in skill_indices if skill_idx not in existing]
    if not candidates:
        return []
    device = data.x.device
    source = torch.full(
        (len(candidates),),
        occupation_offset + occupation_idx,
        dtype=torch.long,
        device=device,
    )
    target = torch.tensor(
        [skill_offset + skill_idx for skill_idx in candidates],
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        scores = torch.sigmoid(model.decode(embeddings, source, target)).cpu().numpy()
    ranked = sorted(
        zip(candidates, scores.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked[:top_k]


def load_graphsage(checkpoint: Path, in_channels: int) -> GraphSAGELinkPredictor:
    model = GraphSAGELinkPredictor(in_channels=in_channels)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    return model
