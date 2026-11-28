"""Phase 10 test and performance report utilities."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import psutil


def measure_model_loading(root: Path) -> dict[str, object]:
    root = Path(root)
    process = psutil.Process()
    memory_before = process.memory_info().rss
    start = time.perf_counter()
    from src.recommendation.engine import CareerRecommendationEngine
    engine = CareerRecommendationEngine(root)
    load_seconds = time.perf_counter() - start
    memory_after = process.memory_info().rss

    start = time.perf_counter()
    result = engine.recommend([], "technical director", top_k=10)
    inference_seconds = time.perf_counter() - start
    return {
        "engine_load_seconds": round(load_seconds, 6),
        "inference_seconds": round(inference_seconds, 6),
        "memory_delta_bytes": int(memory_after - memory_before),
        "recommendation_count": len(result["recommendations"]),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }


def run_pytest(root: Path) -> dict[str, object]:
    root = Path(root)
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - started
    return {
        "exit_code": int(completed.returncode),
        "elapsed_seconds": round(elapsed, 3),
        "stdout": completed.stdout[-8000:],
        "stderr": completed.stderr[-8000:],
    }


def write_phase10_report(root: Path) -> dict[str, object]:
    root = Path(root)
    performance = measure_model_loading(root)
    test_results = run_pytest(root)
    report = {
        "phase": 10,
        "application": "Career-Path Recommendation Using Graph Neural Networks",
        "performance": performance,
        "tests": test_results,
        "launch_command": "python -m streamlit run app.py",
        "testing_command": "python -m pytest -q",
        "known_issues": [
            "Streamlit browser automation was not available for full visual interaction.",
            "Phase 7 has no multi-seed statistical evidence.",
            "No individual-user graph nodes are modeled.",
        ],
    }
    report_dir = root / "reports" / "phase10"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "phase10_test_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report
