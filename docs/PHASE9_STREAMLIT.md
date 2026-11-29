# Phase 9 - Streamlit Application

## Run

From the project root:

```powershell
python -m streamlit run app.py
```

The application opens in the browser at the Streamlit local URL.

## Pages

- Home / Overview
- Career Recommendation
- Recommendation Results
- Skill Gap Analysis
- Model Performance
- About / Methodology

## Reused components

The application uses `CareerRecommendationEngine` without duplicating matching or scoring logic. It loads the selected GraphSAGE or R-GCN checkpoint and integrated graph files through the existing engine.

## Skill gap

The coverage denominator is the number of unique ESCO skills associated with the selected occupation in `occupation_skill_edges.csv`.

```text
coverage = 100 * matched occupation-associated skills / total occupation-associated skills
```

Unknown or ambiguous user skills are not counted as acquired skills. Recommendation candidates are ranked over the skill catalogue; they are not restricted to the known occupation-skill links used for coverage. A candidate without a direct ESCO link is labeled accordingly.

## Model performance

The page reads the saved Phase 7 comparison and evaluation report. It displays measured test metrics and labels ranking metrics as sampled-candidate results; it does not generate demonstration predictions.
