import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Phase9StreamlitTests(unittest.TestCase):
    def test_app_file_exists(self):
        self.assertTrue((ROOT / "app.py").is_file())

    def test_app_uses_existing_engine(self):
        source = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn("CareerRecommendationEngine", source)
        self.assertIn("engine.recommend", source)
        self.assertNotIn("model.predict", source)

    def test_required_project_pages_exist_in_navigation(self):
        source = (ROOT / "app.py").read_text(encoding="utf-8")
        for page_name in [
            "Home / Overview",
            "Career Recommendation",
            "Recommendation Results",
            "Skill Gap Analysis",
            "About / Methodology",
        ]:
            self.assertIn(page_name, source)


if __name__ == "__main__":
    unittest.main()
