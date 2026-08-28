import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config
from llm.ollama import generate
from rag.prompts import build_recurring_issues_prompt


def detect_recurring_issues(calls_with_summaries: list[dict[str, Any]]) -> str:
    """Prend une liste d'appels ayant un call_summary non vide et retourne
    l'analyse des problèmes récurrents générée par le LLM."""
    summarized_chunks = [
        {"text": c["call_summary"], "metadata": {
            "call_id": c["call_id"], "agent_id": c.get("agent_id"), "call_date": c.get("call_date"),
        }}
        for c in calls_with_summaries if c.get("call_summary")
    ]
    if not summarized_chunks:
        return "Aucun résumé disponible pour cette période."

    prompt = build_recurring_issues_prompt(summarized_chunks)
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
    calls = load_summarized_calls()
    print(f"[problems] analyse de {len(calls)} appels")

    analysis = detect_recurring_issues(calls)
    print(f"\n{analysis}")