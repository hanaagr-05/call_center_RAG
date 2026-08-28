import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config
from llm.ollama import generate
from rag.prompts import build_recommendations_prompt


def generate_recommendations(calls_with_summaries: list[dict[str, Any]], agent_id: str | None = None) -> str:
    """Génère des recommandations à partir des résumés d'appels fournis.
    Si `agent_id` est précisé, filtre d'abord sur cet agent."""
    if agent_id:
        calls_with_summaries = [c for c in calls_with_summaries if c.get("agent_id") == agent_id]

    summarized_chunks = [
        {"text": c["call_summary"], "metadata": {
            "call_id": c["call_id"], "agent_id": c.get("agent_id"), "call_date": c.get("call_date"),
        }}
        for c in calls_with_summaries if c.get("call_summary")
    ]
    if not summarized_chunks:
        return "Aucun résumé disponible pour générer des recommandations."

    prompt = build_recommendations_prompt(summarized_chunks, agent_id=agent_id)
    return generate(prompt).strip()


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_summarized_calls() -> list[dict[str, Any]]:
    path = Path(config.DATA_DIR) / "calls_summarized.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable. Lancez d'abord: python -m analysis.summaries")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    agent_id = sys.argv[1] if len(sys.argv) > 1 else None
    calls = load_summarized_calls()
    scope = f"agent {agent_id}" if agent_id else "toute l'équipe"
    print(f"[recommendations] analyse pour {scope}")

    recs = generate_recommendations(calls, agent_id=agent_id)
    print(f"\n{recs}")