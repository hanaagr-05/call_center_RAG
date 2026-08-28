import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config


def _parse_date(date_str: str | None):
    if not date_str:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(date_str[:19], fmt)
        except ValueError:
            continue
    return None


def filter_calls_by_period(calls: list[dict[str, Any]], start: datetime, end: datetime) -> list[dict[str, Any]]:
    result = []
    for c in calls:
        d = _parse_date(c.get("call_date"))
        if d and start <= d <= end:
            result.append(c)
    return result


def compute_kpis(calls: list[dict[str, Any]]) -> dict[str, Any]:
    """Calcule un ensemble de KPI globaux sur une liste d'appels (déjà
    filtrée sur la période souhaitée en amont, si besoin)."""
    if not calls:
        return {"n_calls": 0}

    status_counts = Counter(c.get("call_status", "unknown") for c in calls)
    durations = [c["duration"] for c in calls if c.get("duration") is not None]

    calls_per_agent = Counter(c.get("agent_id", "unknown") for c in calls)

    conversation_calls = [c for c in calls if c.get("call_status") == config.CALL_STATUS_CONVERSATION]
    avg_turns = (
        sum(c.get("n_turns", 0) for c in conversation_calls) / len(conversation_calls)
        if conversation_calls else 0
    )

    # taux de "réussite" grossier : proportion d'appels qui sont de vraies
    # conversations plutôt que voicemail/vide -- KPI simple mais honnête,
    # vu qu'on n'a pas de call_result qualifié disponible dans ce projet.
    contact_rate = status_counts.get(config.CALL_STATUS_CONVERSATION, 0) / len(calls)

    per_agent_kpis = {}
    for agent_id in calls_per_agent:
        agent_calls = [c for c in calls if c.get("agent_id") == agent_id]
        agent_status = Counter(c.get("call_status") for c in agent_calls)
        agent_conv = [c for c in agent_calls if c.get("call_status") == config.CALL_STATUS_CONVERSATION]
        per_agent_kpis[agent_id] = {
            "n_calls": len(agent_calls),
            "n_conversations": agent_status.get(config.CALL_STATUS_CONVERSATION, 0),
            "n_voicemail": agent_status.get(config.CALL_STATUS_VOICEMAIL, 0),
            "n_empty": agent_status.get(config.CALL_STATUS_EMPTY, 0),
            "contact_rate": round(agent_status.get(config.CALL_STATUS_CONVERSATION, 0) / len(agent_calls), 3),
            "avg_duration_seconds": round(
                sum(c["duration"] for c in agent_conv if c.get("duration")) / max(len(agent_conv), 1), 1
            ),
        }

    return {
        "n_calls": len(calls),
        "status_breakdown": dict(status_counts),
        "contact_rate": round(contact_rate, 3),
        "avg_duration_seconds": round(sum(durations) / len(durations), 1) if durations else 0,
        "avg_turns_per_conversation": round(avg_turns, 1),
        "calls_per_agent": dict(calls_per_agent),
        "per_agent": per_agent_kpis,
    }


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_calls() -> list[dict[str, Any]]:
    # utilise calls_summarized.jsonl si disponible (résumés inclus), sinon
    # retombe sur calls_cleaned.jsonl (les KPI n'ont pas besoin des résumés)
    for filename in ("calls_summarized.jsonl", config.CLEANED_CACHE_FILE):
        path = Path(config.DATA_DIR) / filename
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return [json.loads(line) for line in f]
    raise FileNotFoundError("Aucun fichier d'appels trouvé. Lancez d'abord preprocessing.cleaning.")


if __name__ == "__main__":
    calls = load_calls()
    kpis = compute_kpis(calls)
    print(json.dumps(kpis, ensure_ascii=False, indent=2))