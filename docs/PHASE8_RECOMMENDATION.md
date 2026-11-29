# Phase 8 - Personalized Career-Path Recommendation Engine

## Architecture

Phase 8 reuses the validation-selected GraphSAGE or R-GCN checkpoint from Phase 7.

The engine has four components:

- `profile_processor.py`: normalizes and matches user skills and target occupations
- `candidate_generator.py`: creates eligible candidates from the ESCO skill catalogue
- `explainer.py`: produces dataset-grounded supporting information
- `engine.py`: loads the graph and checkpoint, scores candidates, excludes acquired skills, and ranks results

## Input

The recommendation function accepts:

- a list of existing skill names
- a target occupation name or ESCO URI
- top-K

## Matching

Skills and occupations use exact matching first. Ambiguous or unknown names do not receive a forced match.

Accepted match statuses are `matched`; uncertain or unknown inputs appear in the unmatched/ambiguous output fields.

Accepted LinkedIn job-title mappings can be reused when a target is not itself an ESCO occupation label.

## Candidate generation

Candidates are all unique ESCO skills except those already matched in the user's profile. Candidate generation does not inspect the complete target occupation-skill relation table, avoiding an oracle that restricts recommendations to known positive links. Consequently, a result can lack a direct ESCO occupation-skill relationship; this is disclosed in the explanation fields.

This avoids recommending every skill in the ESCO taxonomy and preserves occupation context.

## Model scoring

The selected GNN calculates a sigmoid-compatible occupation-skill score from its trained MLP decoder. R-GCN inference retains the six typed forward/reverse relations.

The score is an uncalibrated compatibility score. It does not represent an individual user's personal preference or likelihood of career success.

Personalization is currently implemented as:

1. occupation targeting
2. acquisition of existing skills
3. exclusion of matched acquired skills
4. occupation-specific candidate ranking

## Explanations

Each output includes:

- skill name
- ESCO URI
- model score
- skill description
- essential/optional relationship metadata when a direct ESCO link is present

The engine never claims that a skill is essential unless the ESCO relationship field says so.

## Limitations

- The graph does not contain individual user nodes.
- Ambiguous and unknown profile inputs are reported rather than forced.
- LinkedIn skill-category mappings are not used to generate personalized user skills.
- Fuzzy scores are matching evidence, not calibrated probabilities.
- One seed is currently used; the Phase 7 evaluation must be rerun under the corrected protocol before claiming final results.
