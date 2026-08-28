"""
Rapport quotidien : combine les KPI (calcul direct) et l'analyse LLM
(problèmes récurrents, recommandations) sur les appels d'une seule
journée.

Usage:
    python -m reports.daily 2026-08-01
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


def generate_daily_report(date_str: str, calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Génère le rapport pour une journée donnée (format 'YYYY-MM-DD')."""
    if calls is None:
        calls = load_calls()

    day_start = datetime.strptime(date_str, "%Y-%m-%d")
    day_end = day_start + timedelta(days=1) - timedelta(seconds=1)

    day_calls = filter_calls_by_period(calls, day_start, day_end)
    kpis = compute_kpis(day_calls)

    if kpis["n_calls"] == 0:
        return {"date": date_str, "kpis": kpis, "recurring_issues": None, "recommendations": None}

    recurring_issues = detect_recurring_issues(day_calls)
    recommendations = generate_recommendations(day_calls)

    return {
        "date": date_str,
        "kpis": kpis,
        "recurring_issues": recurring_issues,
        "recommendations": recommendations,
    }


def save_report(report: dict[str, Any]) -> Path:
    out_dir = Path(config.DATA_DIR) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"daily_{report['date']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return out_path


if __name__ == "__main__":
    date_str = sys.argv[1] if len(sys.argv) > 1 else datetime.now().strftime("%Y-%m-%d")
    report = generate_daily_report(date_str)
    out_path = save_report(report)

    print(f"[daily report] {date_str} : {report['kpis']['n_calls']} appels")
    print(f"[daily report] sauvegardé dans {out_path}")
    if report["recurring_issues"]:
        print(f"\nProblèmes récurrents:\n{report['recurring_issues']}")