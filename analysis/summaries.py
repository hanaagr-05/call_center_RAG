import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config
from llm.ollama import generate
from rag.prompts import build_call_summary_prompt


def summarize_call(call: dict[str, Any]) -> str:
    """Génère le résumé d'un seul appel à partir de son texte complet."""
    if not call.get("full_text"):
        return ""
    prompt = build_call_summary_prompt(call["full_text"])
    return generate(prompt).strip()


def summarize_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Résume tous les appels de statut 'conversation' d'une liste. Les
    empty/voicemail reçoivent un résumé vide plutôt que d'être ignorés,
    pour garder une correspondance 1-pour-1 avec la liste d'entrée."""
    summarized = []
    for call in calls:
        if call.get("call_status") != config.CALL_STATUS_CONVERSATION:
            summary = ""
        else:
            summary = summarize_call(call)
        summarized.append({**call, "call_summary": summary})
    return summarized


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_cleaned_calls() -> list[dict[str, Any]]:
    path = Path(config.DATA_DIR) / config.CLEANED_CACHE_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} introuvable. Lancez d'abord: python -m preprocessing.cleaning")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_summaries(calls: list[dict[str, Any]]) -> Path:
    out_path = Path(config.DATA_DIR) / "calls_summarized.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for c in calls:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return out_path


if __name__ == "__main__":
    calls = load_cleaned_calls()
    conv_calls = [c for c in calls if c.get("call_status") == config.CALL_STATUS_CONVERSATION]
    print(f"[summaries] {len(conv_calls)} conversations à résumer sur {len(calls)} appels")

    summarized = summarize_calls(calls)
    out_path = save_summaries(summarized)
    print(f"[summaries] sauvegardés dans {out_path}")