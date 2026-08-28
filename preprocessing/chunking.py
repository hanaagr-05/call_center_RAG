import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config


def _split_long_turn(text: str, max_chars: int) -> list[str]:
    """Découpe un tour de parole anormalement long en sous-segments, en
    essayant de couper sur une phrase plutôt qu'au milieu d'un mot."""
    if len(text) <= max_chars:
        return [text]

    parts = []
    current = ""
    for sentence in text.replace("!", ".").replace("?", ".").split("."):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(current) + len(sentence) + 2 > max_chars and current:
            parts.append(current.strip())
            current = sentence
        else:
            current = f"{current}. {sentence}" if current else sentence
    if current:
        parts.append(current.strip())
    return parts or [text[:max_chars]]


def make_parent_chunk(call: dict[str, Any]) -> dict[str, Any]:
    """Chunk parent : représente l'appel entier (métadonnées + texte complet).
    Sert de contexte élargi au moment de la génération, jamais recherché
    directement."""
    return {
        "chunk_id": f"parent_{call['call_id']}",
        "parent_id": None,
        "chunk_type": "parent",
        "call_id": call["call_id"],
        "agent_id": call.get("agent_id"),
        "call_date": call.get("call_date"),
        "duration": call.get("duration"),
        "call_status": call["call_status"],
        "languages_present": call.get("languages_present", []),
        "n_turns": call["n_turns"],
        "text": call["full_text"],
    }


def make_minimal_chunk(call: dict[str, Any]) -> dict[str, Any]:
    """Pour les appels 'empty' ou 'voicemail' : un seul chunk, pas de
    découpage enfant. Le texte est court (souvent vide ou un message
    automatique), inutile de le fragmenter."""
    return {
        "chunk_id": f"minimal_{call['call_id']}",
        "parent_id": None,
        "chunk_type": "minimal",
        "call_id": call["call_id"],
        "agent_id": call.get("agent_id"),
        "call_date": call.get("call_date"),
        "duration": call.get("duration"),
        "call_status": call["call_status"],
        "languages_present": call.get("languages_present", []),
        "n_turns": call["n_turns"],
        "text": call["full_text"] or f"[{call['call_status']}] appel sans contenu exploitable",
    }


def make_child_chunks(call: dict[str, Any]) -> list[dict[str, Any]]:
    """Découpe les tours d'une conversation en chunks enfants avec
    chevauchement, en respectant les tours de parole."""
    turns = call["turns"]
    if not turns:
        return []

    window = config.CHILD_CHUNK_TURNS
    overlap = config.CHILD_CHUNK_OVERLAP
    step = max(window - overlap, 1)

    children = []
    for start_idx in range(0, len(turns), step):
        window_turns = turns[start_idx:start_idx + window]
        if not window_turns:
            continue

        lines = []
        for t in window_turns:
            for seg in _split_long_turn(t["text"], config.CHILD_CHUNK_MAX_CHARS):
                lines.append(f"{t['speaker']}: {seg}")
        chunk_text = "\n".join(lines)

        speakers_present = sorted({t["speaker"] for t in window_turns})
        languages_in_chunk = sorted({t.get("language", "unknown") for t in window_turns})

        children.append({
            "chunk_id": f"child_{call['call_id']}_{start_idx}",
            "parent_id": f"parent_{call['call_id']}",
            "chunk_type": "child",
            "call_id": call["call_id"],
            "agent_id": call.get("agent_id"),
            "call_date": call.get("call_date"),
            "call_status": call["call_status"],
            "speakers_present": speakers_present,
            "languages_present": languages_in_chunk,
            "turn_index_start": start_idx,
            "turn_index_end": start_idx + len(window_turns) - 1,
            "text": chunk_text,
        })

        if start_idx + window >= len(turns):
            break

    return children


def chunk_call(call: dict[str, Any]) -> list[dict[str, Any]]:
    """Retourne la liste des chunks pour un appel, selon son call_status :
    - conversation -> [parent, child_1, child_2, ...]
    - empty / voicemail -> [minimal]
    """
    if call["call_status"] in config.NO_DETAILED_CHUNKING_STATUSES:
        return [make_minimal_chunk(call)]

    parent = make_parent_chunk(call)
    children = make_child_chunks(call)
    # Un statut "conversation" avec 0 tour utile après nettoyage (rare mais
    # possible) -> on retombe sur un chunk minimal plutôt que parent seul.
    if not children:
        return [make_minimal_chunk(call)]
    return [parent] + children


def chunk_all_calls(calls: list[dict[str, Any]]) -> list[dict[str, Any]]:
    all_chunks = []
    for call in calls:
        all_chunks.extend(chunk_call(call))
    return all_chunks


def save_chunks(chunks: list[dict[str, Any]]) -> Path:
    out_dir = Path(config.DATA_DIR)
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / config.CHUNKS_OUTPUT_FILE
    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return out_path


def load_cleaned_calls() -> list[dict[str, Any]]:
    path = Path(config.DATA_DIR) / config.CLEANED_CACHE_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable. Lancez d'abord: python -m preprocessing.cleaning"
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    calls = load_cleaned_calls()
    chunks = chunk_all_calls(calls)
    out_path = save_chunks(chunks)

    n_parent = sum(1 for c in chunks if c["chunk_type"] == "parent")
    n_child = sum(1 for c in chunks if c["chunk_type"] == "child")
    n_minimal = sum(1 for c in chunks if c["chunk_type"] == "minimal")

    print(f"[chunking] {len(chunks)} chunks générés à partir de {len(calls)} appels")
    print(f"[chunking]   -> {n_parent} chunks parents")
    print(f"[chunking]   -> {n_child} chunks enfants")
    print(f"[chunking]   -> {n_minimal} chunks minimaux (empty/voicemail)")
    print(f"[chunking] sauvegardés dans {out_path}")