"""Training, evaluation, and recommendation utilities for Phase 6 GNN models."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score


RANDOM_SEED = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pair_tensors(
    positive: pd.DataFrame,
    negative: pd.DataFrame,
    occupation_offset: int,
    skill_offset: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    positive_source = torch.tensor(
        occupation_offset + positive["source_idx"].astype(int).to_numpy(),
        dtype=torch.long,
    )
    positive_target = torch.tensor(
        skill_offset + positive["target_idx"].astype(int).to_numpy(),
        dtype=torch.long,
    )
    negative_source = torch.tensor(
        occupation_offset + negative["source_idx"].astype(int).to_numpy(),
        dtype=torch.long,
    )
    negative_target = torch.tensor(
        skill_offset + negative["target_idx"].astype(int).to_numpy(),
        dtype=torch.long,
    )
    source = torch.cat([positive_source, negative_source])
    target = torch.cat([positive_target, negative_target])
    labels = torch.cat(
        [
            torch.ones(len(positive), dtype=torch.float),
            torch.zeros(len(negative), dtype=torch.float),
        ]
    )
    return source, target, labels


def ranking_metrics(
    occupation_id: str,
    positive_ids: set[str],
    candidate_scores: pd.Series,
    candidate_ids: pd.Series,
    k_values: Iterable[int] = (5, 10),
) -> dict[str, float]:
    order = np.argsort(-candidate_scores.to_numpy())
    ranked_ids = candidate_ids.iloc[order].to_numpy()
    relevant = set(positive_ids)
    output = {}
    hit_positions = [i for i, skill_id in enumerate(ranked_ids) if skill_id in relevant]
    rr = 1.0 / (hit_positions[0] + 1) if hit_positions else 0.0
    output["MRR"] = rr
    for k in k_values:
        ranked = ranked_ids[:k]
        hits = sum(skill_id in relevant for skill_id in ranked)
        output[f"Precision@{k}"] = float(hits / k)
        output[f"Recall@{k}"] = float(hits / len(relevant)) if relevant else 0.0
        gains = np.array([1.0 if skill_id in relevant else 0.0 for skill_id in ranked])
        discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
        dcg = float(np.sum(gains * discounts))
        ideal = np.ones(min(k, len(relevant)), dtype=np.float32)
        idcg = float(np.sum(ideal * discounts[:len(ideal)]))
        output[f"NDCG@{k}"] = dcg / idcg if idcg else 0.0
    return output


def evaluate_binary(
    labels: torch.Tensor,
    logits: torch.Tensor,
) -> dict[str, float]:
    y_true = labels.detach().cpu().numpy()
    y_score = torch.sigmoid(logits).detach().cpu().numpy()
    y_pred = (y_score >= 0.5).astype(np.int64)
    true_positive = int(((y_true == 1) & (y_pred == 1)).sum())
    false_positive = int(((y_true == 0) & (y_pred == 1)).sum())
    false_negative = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
    }


def train_model(
    model: nn.Module,
    data,
    train_pairs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    validation_pairs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    device: torch.device,
    epochs: int = 50,
    learning_rate: float = 0.001,
    patience: int = 5,
    edge_type_model: bool = False,
) -> tuple[nn.Module, list[dict[str, float]]]:
    set_seed(RANDOM_SEED)
    model = model.to(device)
    data = data.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss()
    train_source, train_target, train_labels = train_pairs
    validation_source, validation_target, validation_labels = validation_pairs
    train_source, train_target, train_labels = (
        train_source.to(device),
        train_target.to(device),
        train_labels.to(device),
    )
    validation_source, validation_target, validation_labels = (
        validation_source.to(device),
        validation_target.to(device),
        validation_labels.to(device),
    )
    best_state = copy.deepcopy(model.state_dict())
    best_validation_loss = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        if edge_type_model:
            logits = model(
                data.x,
                data.edge_index,
                data.edge_type,
                train_source,
                train_target,
            )
        else:
            logits = model(
                data.x,
                data.edge_index,
                train_source,
                train_target,
            )
        loss = criterion(logits, train_labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            if edge_type_model:
                validation_logits = model(
                    data.x,
                    data.edge_index,
                    data.edge_type,
                    validation_source,
                    validation_target,
                )
            else:
                validation_logits = model(
                    data.x,
                    data.edge_index,
                    validation_source,
                    validation_target,
                )
            validation_loss = criterion(
                validation_logits,
                validation_labels,
            ).item()
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(loss.item()),
                "validation_loss": float(validation_loss),
            }
        )
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    return model, history


def recommend_missing_skills(
    model: nn.Module,
    data,
    occupation_idx: int,
    skill_indices: list[int],
    occupation_offset: int,
    skill_offset: int,
    existing_skill_indices: Iterable[int],
    top_k: int,
    edge_type_model: bool = False,
) -> list[tuple[int, float]]:
    """Rank candidate skill nodes and exclude skills already possessed."""
    model.eval()
    device = data.x.device
    with torch.no_grad():
        if edge_type_model:
            embeddings = model.encode(data.x, data.edge_index, data.edge_type)
        else:
            embeddings = model.encode(data.x, data.edge_index)
        existing = set(existing_skill_indices)
        candidates = [
            skill_idx
            for skill_idx in skill_indices
            if skill_idx not in existing
        ]
        source = torch.tensor(
            [occupation_offset + occupation_idx] * len(candidates),
            dtype=torch.long,
            device=device,
        )
        target = torch.tensor(
            [skill_offset + skill_idx for skill_idx in candidates],
            dtype=torch.long,
            device=device,
        )
        scores = model.decode(embeddings, source, target)
        probabilities = torch.sigmoid(scores).cpu().numpy()
    ranked = sorted(
        zip(candidates, probabilities.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked[:top_k]
