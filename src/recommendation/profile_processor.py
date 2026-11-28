"""Normalize and match user profile labels to ESCO occupations and skills."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import pandas as pd
from rapidfuzz import fuzz, process


_WHITESPACE = re.compile(r"\s+")
_SYMBOLS = re.compile(r"[^\w\s+#.]", flags=re.UNICODE)


def normalize_label(value: object) -> str:
    text = unicodedata.normalize("NFKC", "" if value is None else str(value)).casefold()
    text = text.replace("&", " and ").replace("/", " ").replace("-", " ")
    text = _SYMBOLS.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


def split_alternative_labels(value: object) -> list[str]:
    text = "" if value is None else str(value).strip()
    if not text:
        return []
    return [part.strip() for part in re.split(r"[\r\n|;]+", text) if part.strip()]


@dataclass(frozen=True)
class MatchResult:
    source_text: str
    normalized_text: str
    matched: bool
    status: str
    uri: str
    label: str
    local_idx: int
    score: float
    method: str


def build_label_index(
    nodes: pd.DataFrame,
    uri_column: str,
    idx_column: str,
    preferred_column: str,
) -> tuple[dict[str, list[dict[str, object]]], list[str]]:
    exact: dict[str, list[dict[str, object]]] = {}
    for row in nodes.to_dict("records"):
        uri = str(row[uri_column])
        local_idx = int(row[idx_column])
        labels = [str(row.get(preferred_column, "")).strip()]
        labels.extend(split_alternative_labels(row.get("alternative_labels", "")))
        labels.extend(split_alternative_labels(row.get("altLabels", "")))
        for label in labels:
            normalized = normalize_label(label)
            if not normalized:
                continue
            exact.setdefault(normalized, []).append(
                {
                    "uri": uri,
                    "local_idx": local_idx,
                    "label": label,
                    "label_type": "preferred"
                    if normalize_label(label) == normalize_label(row.get(preferred_column, ""))
                    else "alternative",
                }
            )
    return exact, list(exact)


def match_one(
    source_text: str,
    exact_index: dict[str, list[dict[str, object]]],
    choices: list[str],
) -> MatchResult:
    normalized = normalize_label(source_text)
    exact_candidates = exact_index.get(normalized, [])
    if normalized and exact_candidates:
        unique = {}
        for candidate in exact_candidates:
            unique[candidate["uri"]] = candidate
        candidates = list(unique.values())
        if len(candidates) == 1:
            candidate = candidates[0]
            return MatchResult(
                source_text,
                normalized,
                True,
                "matched",
                str(candidate["uri"]),
                str(candidate["label"]),
                int(candidate["local_idx"]),
                100.0,
                "exact",
            )
        return MatchResult(
            source_text,
            normalized,
            False,
            "ambiguous",
            "",
            "",
            -1,
            100.0,
            "exact",
        )

    if not normalized:
        return MatchResult(source_text, normalized, False, "unmatched", "", "", -1, 0.0, "none")

    fuzzy_matches = process.extract(normalized, choices, scorer=fuzz.WRatio, limit=3)
    if not fuzzy_matches:
        return MatchResult(source_text, normalized, False, "unmatched", "", "", -1, 0.0, "none")

    top_label, top_score, _ = fuzzy_matches[0]
    second_score = float(fuzzy_matches[1][1]) if len(fuzzy_matches) > 1 else 0.0
    margin = float(top_score) - second_score
    candidates = exact_index.get(top_label, [])
    if top_score >= 95.0 and margin >= 5.0 and len(candidates) == 1:
        candidate = candidates[0]
        return MatchResult(
            source_text,
            normalized,
            True,
            "matched",
            str(candidate["uri"]),
            str(candidate["label"]),
            int(candidate["local_idx"]),
            float(top_score),
            "fuzzy",
        )
    if top_score >= 80.0:
        return MatchResult(
            source_text,
            normalized,
            False,
            "ambiguous",
            "",
            "",
            -1,
            float(top_score),
            "fuzzy",
        )
    return MatchResult(
        source_text,
        normalized,
        False,
        "unmatched",
        "",
        "",
        -1,
        float(top_score),
        "fuzzy",
    )


def process_skill_profile(
    user_skills: list[str],
    skill_nodes: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    exact, choices = build_label_index(
        skill_nodes,
        "skill_uri",
        "skill_idx",
        "preferred_label",
    )
    matched_rows = []
    unmatched_rows = []
    seen = set()
    for skill_name in user_skills:
        normalized = normalize_label(skill_name)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result = match_one(str(skill_name), exact, choices)
        row = {
            "source_text": result.source_text,
            "normalized_text": result.normalized_text,
            "status": result.status,
            "esco_uri": result.uri,
            "esco_label": result.label,
            "skill_idx": result.local_idx,
            "similarity_score": result.score,
            "matching_method": result.method,
        }
        if result.status == "matched":
            matched_rows.append(row)
        else:
            unmatched_rows.append(row)
    matched_columns = [
        "source_text",
        "normalized_text",
        "status",
        "esco_uri",
        "esco_label",
        "skill_idx",
        "similarity_score",
        "matching_method",
    ]
    unmatched_columns = matched_columns.copy()
    return (
        pd.DataFrame(matched_rows, columns=matched_columns),
        pd.DataFrame(unmatched_rows, columns=unmatched_columns),
    )


def match_target_occupation(
    target_occupation: str,
    occupation_nodes: pd.DataFrame,
) -> MatchResult:
    exact, choices = build_label_index(
        occupation_nodes,
        "occupation_uri",
        "occupation_idx",
        "preferred_label",
    )
    normalized_uri = normalize_label(target_occupation)
    uri_matches = occupation_nodes[
        occupation_nodes["occupation_uri"].astype(str).str.strip().eq(str(target_occupation).strip())
    ]
    if len(uri_matches) == 1:
        row = uri_matches.iloc[0]
        return MatchResult(
            str(target_occupation),
            normalized_uri,
            True,
            "matched",
            str(row["occupation_uri"]),
            str(row["preferred_label"]),
            int(row["occupation_idx"]),
            100.0,
            "uri",
        )
    return match_one(str(target_occupation), exact, choices)
