import json
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config


def _log_path() -> Path:
    path = Path(config.DATA_DIR) / config.QUERY_LOG_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def log_query(
    query: str,
    answer: str,
    chunk_ids: list[str],
    latency_seconds: float,
    source: str = "chain",
    extra: dict[str, Any] | None = None,
) -> None:
    """Ajoute une ligne au journal des requêtes (append-only, format JSONL
    pour pouvoir l'analyser facilement plus tard avec pandas si besoin)."""
    entry = {
        "timestamp": datetime.now().isoformat(),
        "source": source,  # "chain" (question simple) ou "agent" (analytique)
        "query": query,
        "answer_length": len(answer),
        "n_chunks_used": len(chunk_ids),
        "chunk_ids": chunk_ids,
        "latency_seconds": round(latency_seconds, 3),
    }
    if extra:
        entry.update(extra)

    with open(_log_path(), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


@contextmanager
def timed_query(query: str, source: str = "chain"):
    """Context manager pratique : mesure automatiquement la latence autour
    d'un bloc de code, et expose un objet sur lequel on renseigne le
    résultat avant la sortie du bloc.

    Exemple :
        with timed_query(query) as t:
            result = answer_question(query)
            t.set_result(result["answer"], [c["chunk_id"] for c in result["sources"]])
    """
    class _Tracker:
        def __init__(self):
            self.answer = ""
            self.chunk_ids: list[str] = []
            self.extra: dict[str, Any] = {}

        def set_result(self, answer: str, chunk_ids: list[str], **extra):
            self.answer = answer
            self.chunk_ids = chunk_ids
            self.extra = extra

    tracker = _Tracker()
    start = time.perf_counter()
    try:
        yield tracker
    finally:
        elapsed = time.perf_counter() - start
        log_query(query, tracker.answer, tracker.chunk_ids, elapsed, source=source, extra=tracker.extra)


def load_query_log() -> list[dict[str, Any]]:
    path = _log_path()
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]