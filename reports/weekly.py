"""
Rapport hebdomadaire : même principe que reports/daily.py, sur une
fenêtre de 7 jours à partir d'une date de début (généralement un lundi).

Usage:
    python -m reports.weekly 2026-08-01
"""
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config
from analysis.kpies import compute_kpis, filter_calls_by_period, load_calls
from analysis.problems import detect_recurring_issues
from analysis.recommendations import generate_recommendations


def generate_weekly_report(week_start_str: str, calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Génère le rapport pour les 7 jours débutant à `week_start_str`
    (format 'YYYY-MM-DD')."""
    if calls is None:
        calls = load_calls()

    week_start = datetime.strptime(week_start_str, "%Y-%m-%d")
    week_end = week_start + timedelta(days=7) - timedelta(seconds=1)

    week_calls = filter_calls_by_period(calls, week_start, week_end)
    kpis = compute_kpis(week_calls)

    if kpis["n_calls"] == 0:
        return {
            "week_start": week_start_str,
            "week_end": week_end.strftime("%Y-%m-%d"),
            "kpis": kpis, "recurring_issues": None, "recommendations": None,
        }

    recurring_issues = detect_recurring_issues(week_calls)
    recommendations = generate_recommendations(week_calls)

    return {
        "week_start": week_start_str,
        "week_end": week_end.strftime("%Y-%m-%d"),
        "kpis": kpis,
        "recurring_issues": recurring_issues,
        "recommendations": recommendations,
    }


def save_report(report: dict[str, Any]) -> Path:
    out_dir = Path(config.DATA_DIR) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"weekly_{report['week_start']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return out_path


if __name__ == "__main__":
    week_start_str = sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime("%Y-%m-%d")
    report = generate_weekly_report(week_start_str)
    out_path = save_report(report)

    print(f"[weekly report] {report['week_start']} -> {report['week_end']} : {report['kpis']['n_calls']} appels")
    print(f"[weekly report] sauvegardé dans {out_path}")