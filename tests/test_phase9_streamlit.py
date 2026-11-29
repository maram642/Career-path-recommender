import sys
import unittest
from io import StringIO
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ui.charts import build_occupation_graph_figure
from src.ui.pages import PAGE_NAMES, recommendations_to_csv


class Phase9StreamlitTests(unittest.TestCase):
    def test_app_file_exists(self):
        self.assertTrue((ROOT / "app.py").is_file())

    def test_app_uses_existing_engine(self):
        app_source = (ROOT / "app.py").read_text(encoding="utf-8")
        page_source = (ROOT / "src" / "ui" / "pages.py").read_text(encoding="utf-8")
        self.assertIn("CareerRecommendationEngine", app_source)
        self.assertIn("engine.recommend", page_source)
        self.assertNotIn("model.predict", app_source + page_source)

    def test_required_project_pages_exist_in_navigation(self):
        self.assertEqual(
            PAGE_NAMES,
            (
                "Overview",
                "Career Recommendation",
                "Recommendation Results",
                "Skill Gap Analysis",
                "Model Performance",
                "About / Methodology",
            ),
        )

    def test_performance_page_reports_missing_corrected_evaluation(self):
        source = (ROOT / "src" / "ui" / "pages.py").read_text(encoding="utf-8")
        self.assertIn("Corrected model comparison results have not been evaluated", source)
        self.assertIn('"model_comparison.csv"', source)

    def test_csv_export_preserves_ranked_model_results(self):
        csv_text = recommendations_to_csv(
            [
                {
                    "skill_name": "Skill one",
                    "skill_uri": "skill:one",
                    "model_score": 0.81,
                    "score_kind": "uncalibrated_sigmoid_compatibility_score",
                },
                {
                    "skill_name": "Skill two",
                    "skill_uri": "skill:two",
                    "model_score": 0.62,
                    "score_kind": "uncalibrated_sigmoid_compatibility_score",
                },
            ]
        )
        exported = pd.read_csv(StringIO(csv_text))

        self.assertEqual(exported["rank"].tolist(), [1, 2])
        self.assertEqual(exported["skill_uri"].tolist(), ["skill:one", "skill:two"])
        self.assertEqual(exported["model_score"].tolist(), [0.81, 0.62])

    def test_graph_visualization_uses_occupation_skill_and_job_edges(self):
        occupation_uri = "occupation:test"
        skill_uri = "skill:test"
        job_id = "job:test"
        occupations = pd.DataFrame(
            [{"occupation_uri": occupation_uri, "preferred_label": "Test occupation"}]
        )
        skills = pd.DataFrame(
            [{"skill_uri": skill_uri, "preferred_label": "Test skill"}]
        )
        jobs = pd.DataFrame([{"job_id": job_id, "job_idx": "1", "title": "Test job"}])
        occupation_skill = pd.DataFrame(
            [
                {
                    "source_id": occupation_uri,
                    "target_id": skill_uri,
                    "esco_relation_type": "essential",
                    "skill_label": "Test skill",
                }
            ]
        )
        job_occupation = pd.DataFrame(
            [
                {
                    "source_id": job_id,
                    "target_id": occupation_uri,
                    "mapping_status": "accepted",
                }
            ]
        )
        job_skill = pd.DataFrame(
            [
                {
                    "source_id": job_id,
                    "target_id": skill_uri,
                    "mapping_status": "accepted",
                }
            ]
        )

        figure = build_occupation_graph_figure(
            occupation_uri,
            occupations,
            skills,
            jobs,
            occupation_skill,
            job_occupation,
            job_skill,
        )

        trace_names = {trace.name for trace in figure.data}
        self.assertIn("Occupation -> essential ESCO skill", trace_names)
        self.assertIn("Accepted job -> occupation mapping", trace_names)
        self.assertIn("Accepted job -> skill mapping", trace_names)
        self.assertIn("Test skill", figure.data[-1].text)


if __name__ == "__main__":
    unittest.main()
