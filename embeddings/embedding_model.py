import json
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config

_model = None  # singleton, chargé au premier besoin


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        print(f"[embeddings] chargement de {config.EMBEDDING_MODEL_NAME} "
              f"sur {config.EMBEDDING_DEVICE} (premier appel, peut prendre du temps)...")
        _model = SentenceTransformer(config.EMBEDDING_MODEL_NAME, device=config.EMBEDDING_DEVICE)
    return _model


def embed_texts(texts: list[str], is_query: bool = False) -> list[list[float]]:
    if not texts:
        return []

    model = get_model()
    prefix = config.EMBEDDING_QUERY_PREFIX if is_query else ""
    prepared = [f"{prefix}{t}" for t in texts]

    embeddings = model.encode(
        prepared,
        batch_size=config.EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,   # nécessaire pour une similarité cosinus correcte
        show_progress_bar=len(prepared) > 50,
    )
    return embeddings.tolist()


def embed_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    texts = [c["text"] for c in chunks]
    vectors = embed_texts(texts, is_query=False)

    enriched = []
    for chunk, vector in zip(chunks, vectors):
        enriched_chunk = dict(chunk)
        enriched_chunk["embedding"] = vector
        enriched.append(enriched_chunk)
    return enriched


def embed_query(query: str) -> list[float]:
    return embed_texts([query], is_query=True)[0]


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_chunks() -> list[dict[str, Any]]:
    path = Path(config.DATA_DIR) / config.CHUNKS_OUTPUT_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable. Lancez d'abord: python -m preprocessing.chunking"
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def save_embedded_chunks(chunks: list[dict[str, Any]]) -> Path:
    out_dir = Path(config.DATA_DIR)
    out_path = out_dir / "chunks_embedded.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    return out_path


if __name__ == "__main__":
    chunks = load_chunks()
    print(f"[embeddings] {len(chunks)} chunks à traiter")

    embedded = embed_chunks(chunks)
    out_path = save_embedded_chunks(embedded)

    dim = len(embedded[0]["embedding"]) if embedded else 0
    print(f"[embeddings] dimension des vecteurs : {dim}")
    print(f"[embeddings] sauvegardés dans {out_path}")