import hashlib
import json
from pathlib import Path
from typing import Any

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config


def _cache_path() -> Path:
    path = Path(config.DATA_DIR) / config.CACHE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _make_key(query: str, where: dict[str, Any] | None, source: str) -> str:
    """Clé de cache déterministe basée sur la question, les filtres, et
    la source (chain vs agent) -- deux appels identiques doivent donner
    la même clé, deux appels différents (même légèrement) ne doivent pas
    se percuter."""
    raw = json.dumps({"query": query, "where": where, "source": source}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def get_cached(query: str, where: dict[str, Any] | None = None, source: str = "chain") -> dict[str, Any] | None:
    """Retourne la réponse en cache si elle existe, sinon None. Ne lève
    jamais d'exception sur un cache absent ou corrompu -- le cache est un
    bonus, pas une dépendance critique."""
    if not config.CACHE_ENABLED:
        return None

    path = _cache_path()
    if not path.exists():
        return None

    key = _make_key(query, where, source)
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                entry = json.loads(line)
                if entry.get("key") == key:
                    return entry.get("result")
    except (json.JSONDecodeError, OSError):
        return None
    return None


def set_cached(query: str, result: dict[str, Any], where: dict[str, Any] | None = None, source: str = "chain") -> None:
    if not config.CACHE_ENABLED:
        return

    key = _make_key(query, where, source)
    entry = {"key": key, "query": query, "source": source, "result": result}
    with open(_cache_path(), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def clear_cache() -> None:
    path = _cache_path()
    if path.exists():
        path.unlink()