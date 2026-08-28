import json
import sys
from pathlib import Path
from typing import Any

import pymysql
import pymysql.cursors

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config


def get_connection():
    return pymysql.connect(
        host=config.MYSQL_CONFIG["host"],
        port=config.MYSQL_CONFIG["port"],
        user=config.MYSQL_CONFIG["user"],
        password=config.MYSQL_CONFIG["password"],
        database=config.MYSQL_CONFIG["database"],
        cursorclass=pymysql.cursors.DictCursor,
        charset="utf8mb4",
    )


RAW_COLUMNS = [
    config.COL_CALL_ID, config.COL_AGENT_ID,
    config.COL_RECORDED_AT, config.COL_CREATED_AT,
    config.COL_TRANSCRIPT_JSON, config.COL_DURATION,
]


def fetch_calls(limit: int | None = None) -> list[dict[str, Any]]:
    query = f"SELECT {', '.join(RAW_COLUMNS)} FROM {config.CALLS_TABLE}"
    if limit:
        query += f" LIMIT {int(limit)}"

    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()
    finally:
        conn.close()
    return rows


def _normalize_speaker(raw_speaker: str) -> str:
    if raw_speaker is None:
        return "unknown"
    key = str(raw_speaker).strip().lower()
    return config.SPEAKER_MAP.get(key, key)


def _parse_json_field(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return None


def parse_transcript(raw_json: Any) -> list[dict[str, Any]]:
    data = _parse_json_field(raw_json)
    if not data:
        return []
    if isinstance(data, dict):
        data = data.get("turns") or data.get("segments") or []

    turns = []
    for turn in data:
        text = (turn.get(config.JSON_KEY_TEXT) or "").strip()
        if len(text) < config.MIN_TURN_CHARS:
            continue
        turns.append({
            "speaker": _normalize_speaker(turn.get(config.JSON_KEY_SPEAKER)),
            "text": text,
            "time": turn.get(config.JSON_KEY_TIME),
        })
    return turns


def normalize_call(row: dict[str, Any]) -> dict[str, Any]:
    turns = parse_transcript(row.get(config.COL_TRANSCRIPT_JSON))

    def _dt(val):
        return val.isoformat() if hasattr(val, "isoformat") else (str(val) if val else None)

    # recorded_at est souvent NULL dans les données observées -> secours sur created_at
    call_date = row.get(config.COL_RECORDED_AT) or row.get(config.COL_CREATED_AT)

    return {
        "call_id": row[config.COL_CALL_ID],
        "agent_id": row.get(config.COL_AGENT_ID),
        "call_date": _dt(call_date),
        "duration": row.get(config.COL_DURATION),
        "n_turns": len(turns),
        "turns": turns,
        "full_text": "\n".join(f"{t['speaker']}: {t['text']}" for t in turns),
    }


def load_and_cache_calls(limit: int | None = None) -> list[dict[str, Any]]:
    out_dir = Path(config.DATA_DIR)
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / config.CALLS_CACHE_FILE

    rows = fetch_calls(limit=limit)
    calls = [normalize_call(r) for r in rows]

    with open(out_path, "w", encoding="utf-8") as f:
        for call in calls:
            f.write(json.dumps(call, ensure_ascii=False) + "\n")

    n_with_content = sum(1 for c in calls if c["n_turns"] > 0)
    n_empty = len(calls) - n_with_content
    print(f"[ingestion] {len(calls)} appels chargés")
    print(f"[ingestion]   -> {n_with_content} avec transcript exploitable")
    print(f"[ingestion]   -> {n_empty} sans contenu (voicemail, appel vide, etc.)")
    print(f"[ingestion] sauvegardés dans {out_path}")
    return calls


if __name__ == "__main__":
    load_and_cache_calls()