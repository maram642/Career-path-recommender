"""Personalized career recommendation engine built on the selected GraphSAGE checkpoint."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable
from types import SimpleNamespace

import pandas as pd
import torch

from src.gnn.graph_data import GraphProtocol, build_pyg_data, load_graph_tables, split_positive_edges
from src.gnn.models import GraphSAGELinkPredictor
from src.recommendation.candidate_generator import generate_candidates
from src.recommendation.explainer import explain_candidate
from src.recommendation.profile_processor import (
    match_target_occupation,
    normalize_label,
    process_skill_profile,
)


class CareerRecommendationEngine:
    def __init__(self, project_dir: Path) -> None:
        self.project_dir = Path(project_dir)
        self.config_path = (
            self.project_dir / "models" / "phase7" / "selected_model_config.json"
        )
        if not self.config_path.is_file():
            raise FileNotFoundError(f"Missing Phase 7 model config: {self.config_path}")
        import json

        self.config = json.loads(self.config_path.read_text(encoding="utf-8"))
        if self.config.get("selected_model") != "GraphSAGE":
            raise ValueError(
                f"Phase 8 currently supports the selected GraphSAGE model, got "
                f"{self.config.get('selected_model')}"
            )
        self.checkpoint_path = (
            self.project_dir / "models" / "phase7" / "selected_model.pt"
        )
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Missing selected GraphSAGE checkpoint: {self.checkpoint_path}"
            )

        self.frames = load_graph_tables(self.project_dir)
        runtime_cache = (
            self.project_dir / "models" / "phase8" / "graphsage_runtime.pt"
        )
        if runtime_cache.is_file():
            cache = torch.load(runtime_cache, map_location="cpu")
            in_channels = int(cache["in_channels"])
            self.model = GraphSAGELinkPredictor(
                in_channels=in_channels,
                hidden_channels=64,
                embedding_channels=32,
                dropout=0.25,
            )
            self.model.load_state_dict(
                torch.load(self.checkpoint_path, map_location="cpu")
            )
            self.model.eval()
            self.data = SimpleNamespace(
                x=cache["x"],
                edge_index=cache["edge_index"],
                num_nodes=int(cache["num_nodes"]),
                num_node_features=in_channels,
            )
            self.embeddings = cache["embeddings"]
            self.occupation_offset = int(cache["occupation_offset"])
            self.skill_offset = int(cache["skill_offset"])
        else:
            protocol = GraphProtocol(seed=int(self.config.get("seed", 42)))
            positive_splits = split_positive_edges(
                self.frames["occupation_skill"],
                protocol,
            )
            self.data, self.node_ranges, self.offsets = build_pyg_data(
                self.frames,
                positive_splits["train"],
            )
            self.occupation_offset = int(self.offsets["occupation_offset"][0])
            self.skill_offset = int(self.offsets["skill_offset"][0])
            self.model = GraphSAGELinkPredictor(
                in_channels=int(self.data.num_node_features),
                hidden_channels=64,
                embedding_channels=32,
                dropout=0.25,
            )
            self.model.load_state_dict(
                torch.load(self.checkpoint_path, map_location="cpu")
            )
            self.model.eval()
            with torch.no_grad():
                self.embeddings = self.model.encode(
                    self.data.x,
                    self.data.edge_index,
                )
            runtime_cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "in_channels": int(self.data.num_node_features),
                    "x": self.data.x,
                    "edge_index": self.data.edge_index,
                    "embeddings": self.embeddings,
                    "num_nodes": int(self.data.num_nodes),
                    "occupation_offset": self.occupation_offset,
                    "skill_offset": self.skill_offset,
                },
                runtime_cache,
            )

        self.job_mapping = pd.read_csv(
            self.project_dir
            / "data"
            / "processed"
            / "mapping"
            / "linkedin_job_to_esco_occupation.csv",
            dtype=str,
            keep_default_na=False,
        )

    def _map_occupation(self, target_occupation: str) -> tuple[object, list[dict[str, object]]]:
        direct = match_target_occupation(
            str(target_occupation),
            self.frames["occupations"],
        )
        if direct.status == "matched":
            return direct, []

        normalized = normalize_label(target_occupation)
        accepted_jobs = self.job_mapping[
            self.job_mapping["mapping_status"].astype(str).eq("accepted")
        ].copy()
        if accepted_jobs.empty:
            return direct, []

        title_matches = accepted_jobs[
            accepted_jobs["title"].map(normalize_label).eq(normalized)
            | accepted_jobs["title_clean"].map(normalize_label).eq(normalized)
        ].copy()
        title_matches = title_matches[
            title_matches["esco_occupation_uri"].isin(
                set(self.frames["occupations"]["occupation_uri"])
            )
        ].drop_duplicates("esco_occupation_uri")
        if len(title_matches) == 1:
            row = title_matches.iloc[0]
            occupation_uri = str(row["esco_occupation_uri"])
            occupation_row = self.frames["occupations"][
                self.frames["occupations"]["occupation_uri"].eq(occupation_uri)
            ].iloc[0]
            from src.recommendation.profile_processor import MatchResult

            return (
                MatchResult(
                    source_text=str(target_occupation),
                    normalized_text=normalized,
                    matched=True,
                    status="matched",
                    uri=occupation_uri,
                    label=str(occupation_row["preferred_label"]),
                    local_idx=int(occupation_row["occupation_idx"]),
                    score=100.0,
                    method="linkedin_job_mapping",
                ),
                [],
            )
        if len(title_matches) > 1:
            alternatives = [
                {
                    "esco_occupation_uri": str(row["esco_occupation_uri"]),
                    "esco_occupation_label": str(row["esco_occupation_label"]),
                }
                for _, row in title_matches.iterrows()
            ]
            return direct, alternatives
        return direct, []

    def recommend(
        self,
        existing_skills: Iterable[str],
        target_occupation: str,
        top_k: int = 10,
    ) -> dict[str, object]:
        top_k = int(top_k)
        if top_k < 0:
            raise ValueError("top_k must be zero or a positive integer")

        occupation_match, occupation_alternatives = self._map_occupation(
            target_occupation
        )
        if not occupation_match.matched:
            matched_skills, unmatched_skills = process_skill_profile(
                list(existing_skills),
                self.frames["skills"],
            )
            return {
                "target_occupation": str(target_occupation),
                "occupation_match": {
                    "status": occupation_match.status,
                    "esco_uri": occupation_match.uri,
                    "esco_label": occupation_match.label,
                    "similarity_score": occupation_match.score,
                    "method": occupation_match.method,
                },
                "occupation_alternatives": occupation_alternatives,
                "matched_skills": matched_skills.to_dict("records"),
                "unmatched_skills": unmatched_skills.to_dict("records"),
                "recommendations": [],
            }

        matched_skills, unmatched_skills = process_skill_profile(
            list(existing_skills),
            self.frames["skills"],
        )
        existing_uris = set(
            matched_skills["esco_uri"].astype(str).tolist()
        )

        candidates, supporting_relations = generate_candidates(
            occupation_match.uri,
            self.frames["occupation_skill"],
            self.frames["skills"],
            existing_uris,
        )
        if top_k == 0 or candidates.empty:
            return {
                "target_occupation": str(target_occupation),
                "occupation_match": {
                    "status": occupation_match.status,
                    "esco_uri": occupation_match.uri,
                    "esco_label": occupation_match.label,
                    "similarity_score": occupation_match.score,
                    "method": occupation_match.method,
                },
                "occupation_alternatives": occupation_alternatives,
                "matched_skills": matched_skills.to_dict("records"),
                "unmatched_skills": unmatched_skills.to_dict("records"),
                "recommendations": [],
            }

        candidate_skill_indices = candidates["skill_idx"].astype(int).tolist()
        source = torch.full(
            (len(candidate_skill_indices),),
            self.occupation_offset + occupation_match.local_idx,
            dtype=torch.long,
        )
        target = torch.tensor(
            [
                self.skill_offset + skill_idx
                for skill_idx in candidate_skill_indices
            ],
            dtype=torch.long,
        )
        with torch.no_grad():
            logits = self.model.decode(self.embeddings, source, target)
            scores = torch.sigmoid(logits).cpu().numpy()
        candidates = candidates.copy()
        candidates["model_score"] = scores

        recommendations = []
        for _, row in candidates.sort_values(
            "model_score",
            ascending=False,
        ).head(top_k).iterrows():
            relation_row = row
            explanations = explain_candidate(
                relation_row,
                occupation_match.label,
            )
            recommendations.append(
                {
                    "skill_uri": str(row["skill_uri"]),
                    "skill_name": str(row["preferred_label"]),
                    "skill_type": str(row.get("skill_type", "")),
                    "reuse_level": str(row.get("reuseLevel", "")),
                    "description": str(row.get("description", "")),
                    "model_score": float(row["model_score"]),
                    "score_kind": "occupation_skill_link_probability",
                    "occupation_relevance": explanations[
                        "occupation_relevance"
                    ],
                    "supporting_relation_type": explanations[
                        "supporting_relation_type"
                    ],
                }
            )

        return {
            "target_occupation": str(target_occupation),
            "occupation_match": {
                "status": occupation_match.status,
                "esco_uri": occupation_match.uri,
                "esco_label": occupation_match.label,
                "similarity_score": occupation_match.score,
                "method": occupation_match.method,
            },
            "occupation_alternatives": occupation_alternatives,
            "matched_skills": matched_skills.to_dict("records"),
            "unmatched_skills": unmatched_skills.to_dict("records"),
            "recommendations": recommendations,
        }
