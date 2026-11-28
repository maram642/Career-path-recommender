"""Conservative LinkedIn-to-ESCO label matching utilities."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import pandas as pd
from rapidfuzz import fuzz, process


_WHITESPACE = re.compile(r"\s+")
_MATCH_PUNCTUATION = re.compile(r"[^\w\s+#.]", flags=re.UNICODE)
_GENERIC_TOKENS = {
    "and",
    "associate",
    "assistant",
    "chief",
    "coordinator",
    "director",
    "general",
    "junior",
    "lead",
    "manager",
    "officer",
    "senior",
    "specialist",
    "supervisor",
}


def normalize_for_matching(value: object) -> str:
    """Normalize case and separators while retaining technical symbols."""
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = text.replace("&", " and ")
    text = text.replace("/", " ").replace("-", " ")
    text = _MATCH_PUNCTUATION.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip()


@dataclass(frozen=True)
class LabelCandidate:
    uri: str
    label: str
    label_type: str
    skill_type: str = ""
    description: str = ""


def _label_values(value: object) -> list[str]:
    text = "" if value is None else str(value).strip()
    if not text:
        return []
    return [part.strip() for part in re.split(r"[\r\n|;]+", text) if part.strip()]


def build_label_index(
    frame: pd.DataFrame,
    uri_column: str,
    preferred_column: str,
    alternative_column: str,
    skill_type_column: str | None = None,
    description_column: str | None = None,
) -> tuple[dict[str, list[LabelCandidate]], dict[str, LabelCandidate]]:
    """Build normalized exact-match and URI candidate indexes."""
    exact: dict[str, list[LabelCandidate]] = defaultdict(list)
    by_uri: dict[str, LabelCandidate] = {}
    for row in frame.to_dict("records"):
        uri = str(row[uri_column])
        preferred = str(row.get(preferred_column, "")).strip()
        candidate = LabelCandidate(
            uri=uri,
            label=preferred,
            label_type="preferred",
            skill_type=str(row.get(skill_type_column, "")) if skill_type_column else "",
            description=str(row.get(description_column, "")) if description_column else "",
        )
        by_uri[uri] = candidate
        labels = [(preferred, "preferred")]
        labels.extend((label, "alternative") for label in _label_values(row.get(alternative_column, "")))
        for label, label_type in labels:
            normalized = normalize_for_matching(label)
            if normalized:
                exact[normalized].append(
                    LabelCandidate(
                        uri=uri,
                        label=label,
                        label_type=label_type,
                        skill_type=candidate.skill_type,
                        description=candidate.description,
                    )
                )
    return dict(exact), by_uri


def _deduplicate_candidates(candidates: Iterable[tuple[LabelCandidate, float]]) -> list[tuple[LabelCandidate, float]]:
    best_by_uri: dict[str, tuple[LabelCandidate, float]] = {}
    for candidate, score in candidates:
        previous = best_by_uri.get(candidate.uri)
        if previous is None or score > previous[1] or (
            score == previous[1] and candidate.label_type == "preferred"
        ):
            best_by_uri[candidate.uri] = (candidate, float(score))
    return sorted(best_by_uri.values(), key=lambda item: (-item[1], item[0].uri))


def _status(method: str, score: float, candidate_count: int, margin: float) -> str:
    if method == "exact":
        return "accepted" if candidate_count == 1 else "needs_review"
    if score >= 95 and candidate_count == 1 and margin >= 5:
        return "accepted"
    if score >= 80:
        return "needs_review"
    return "unmatched"


def match_values(
    values: pd.DataFrame,
    value_column: str,
    exact_index: dict[str, list[LabelCandidate]],
    by_uri: dict[str, LabelCandidate],
    source_id_column: str,
    limit: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return one primary mapping per source row and a candidate review table."""
    choices = list(exact_index)
    token_index: dict[str, set[str]] = defaultdict(set)
    for label in choices:
        for token in set(label.split()):
            if len(token) >= 3 and token not in _GENERIC_TOKENS:
                token_index[token].add(label)
    primary_rows: list[dict[str, object]] = []
    review_rows: list[dict[str, object]] = []
    match_cache: dict[str, tuple[list[tuple[LabelCandidate, float]], str]] = {}

    for source in values.to_dict("records"):
        source_id = str(source[source_id_column])
        source_label = str(source.get(value_column, ""))
        normalized = normalize_for_matching(source_label)
        exact_candidates = _deduplicate_candidates(
            (candidate, 100.0)
            for candidate in exact_index.get(normalized, [])
        )
        if normalized in match_cache:
            candidates, method = match_cache[normalized]
        elif exact_candidates:
            candidates = exact_candidates[:limit]
            method = "exact"
        elif normalized:
            informative_tokens = [
                token for token in set(normalized.split()) if token in token_index
            ]
            candidate_labels: set[str] = set()
            for token in sorted(
                informative_tokens,
                key=lambda value: (len(token_index[value]), value),
            )[:4]:
                candidate_labels.update(token_index[token])
            if candidate_labels:
                fuzzy_matches = process.extract(
                    normalized,
                    sorted(candidate_labels),
                    scorer=fuzz.WRatio,
                    limit=limit,
                )
                candidates = _deduplicate_candidates(
                    (
                        candidate,
                        float(score),
                    )
                    for label, score, _ in fuzzy_matches
                    for candidate in exact_index[label]
                )
                method = "fuzzy"
            else:
                candidates = []
                method = "none"
        else:
            candidates = []
            method = "none"
        if normalized:
            match_cache[normalized] = (candidates, method)

        top_score = candidates[0][1] if candidates else 0.0
        second_score = candidates[1][1] if len(candidates) > 1 else 0.0
        margin = top_score - second_score if candidates else 0.0
        status = _status(method, top_score, len(candidates), margin)
        occurrence_count = int(source.get("occurrence_count", 1))

        for rank, (candidate, score) in enumerate(candidates, start=1):
            review_rows.append(
                {
                    source_id_column: source_id,
                    "source_label": source_label,
                    "source_normalized_label": normalized,
                    "candidate_rank": rank,
                    "esco_uri": candidate.uri,
                    "esco_label": candidate.label,
                    "candidate_label_type": candidate.label_type,
                    "skill_type": candidate.skill_type,
                    "esco_description": candidate.description,
                    "matching_method": method,
                    "similarity_score": round(float(score), 3),
                    "score_margin_to_next": round(float(margin), 3),
                    "occurrence_count": occurrence_count,
                    "mapping_status": status,
                }
            )

        best = candidates[0] if candidates else (None, 0.0)
        best_candidate, best_score = best
        primary_rows.append(
            {
                source_id_column: source_id,
                "source_label": source_label,
                "source_normalized_label": normalized,
                "esco_uri": best_candidate.uri if best_candidate and status != "unmatched" else "",
                "esco_label": best_candidate.label if best_candidate and status != "unmatched" else "",
                "skill_type": best_candidate.skill_type if best_candidate and status != "unmatched" else "",
                "esco_description": best_candidate.description if best_candidate and status != "unmatched" else "",
                "matching_method": method,
                "similarity_score": round(float(best_score), 3),
                "score_margin_to_next": round(float(margin), 3),
                "candidate_count": len(candidates),
                "occurrence_count": occurrence_count,
                "mapping_status": status,
            }
        )
    return pd.DataFrame(primary_rows), pd.DataFrame(review_rows)


def prepare_job_titles(job_nodes: pd.DataFrame) -> pd.DataFrame:
    """Create one source row per unique LinkedIn title with occurrence counts."""
    required = {"job_idx", "job_id", "title", "title_clean"}
    missing = required - set(job_nodes.columns)
    if missing:
        raise ValueError(f"LinkedIn jobs are missing columns: {sorted(missing)}")
    titles = (
        job_nodes.assign(title_normalized=job_nodes["title"].map(normalize_for_matching))
        .groupby("title_normalized", as_index=False)
        .agg(
            source_label=("title", "first"),
            title_clean=("title_clean", "first"),
            occurrence_count=("job_idx", "size"),
        )
    )
    titles["source_id"] = titles["title_normalized"]
    return titles


def expand_job_mapping(job_nodes: pd.DataFrame, title_mapping: pd.DataFrame) -> pd.DataFrame:
    """Attach the title mapping to every original LinkedIn job."""
    jobs = job_nodes.copy()
    jobs["source_normalized_label"] = jobs["title"].map(normalize_for_matching)
    mapping = title_mapping.drop(
        columns=["source_label", "source_normalized_label"],
        errors="ignore",
    )
    return jobs.merge(
        mapping,
        left_on="source_normalized_label",
        right_on="source_id",
        how="left",
        validate="many_to_one",
        suffixes=("", "_mapping"),
    ).drop(columns=["source_id"], errors="ignore")


def prepare_skill_sources(skill_nodes: pd.DataFrame) -> pd.DataFrame:
    """Prepare all LinkedIn skill categories as mapping sources."""
    required = {"skill_idx", "skill_abr", "skill_name"}
    missing = required - set(skill_nodes.columns)
    if missing:
        raise ValueError(f"LinkedIn skills are missing columns: {sorted(missing)}")
    sources = skill_nodes.copy()
    sources["source_id"] = sources["skill_abr"]
    sources["source_label"] = sources["skill_name"]
    sources["occurrence_count"] = 1
    return sources[["source_id", "source_label", "occurrence_count"]]
