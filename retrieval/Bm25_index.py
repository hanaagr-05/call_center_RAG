import json
import pickle
import re
import sys
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config

_ALL_STOPWORDS = config.BM25_STOPWORDS["fr"] | config.BM25_STOPWORDS["en"]

# Tokenisation simple mais consciente de l'arabe : on sépare sur tout ce
# qui n'est pas une lettre (latine ou arabe) ou un chiffre, ce qui évite
# de couper les mots arabes n'importe où (contrairement à un split(" ")
# naïf qui marche mal si la ponctuation est collée aux mots). Les chiffres
# sont gardés : les identifiants/numéros de compte sont justement le genre
# de terme exact sur lequel BM25 doit exceller par rapport aux embeddings.
_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    if not text:
        return []
    tokens = _TOKEN_PATTERN.findall(text.lower())
    return [t for t in tokens if t not in _ALL_STOPWORDS and len(t) > 1]


class BM25Index:
    """Wrapper autour de rank_bm25 qui garde la correspondance entre les
    positions internes de BM25Okapi et nos chunk_id."""

    def __init__(self, bm25: BM25Okapi, chunk_ids: list[str], texts: list[str]):
        self.bm25 = bm25
        self.chunk_ids = chunk_ids
        self.texts = texts  # gardé pour renvoyer le texte sans dépendre de Qdrant

    def search(self, query: str, top_k: int = 10) -> list[dict[str, Any]]:
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        # top_k indices triés par score décroissant
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue  # pas de match lexical du tout -> inutile de le renvoyer
            results.append({
                "chunk_id": self.chunk_ids[idx],
                "text": self.texts[idx],
                "bm25_score": float(scores[idx]),
            })
        return results


def build_bm25_index(chunks: list[dict[str, Any]]) -> BM25Index:
    chunk_ids = [c["chunk_id"] for c in chunks]
    texts = [c["text"] for c in chunks]
    tokenized_corpus = [tokenize(t) for t in texts]

    bm25 = BM25Okapi(tokenized_corpus)
    return BM25Index(bm25, chunk_ids, texts)


def save_bm25_index(index: BM25Index) -> Path:
    out_path = Path(config.DATA_DIR) / config.BM25_INDEX_FILE
    out_path.parent.mkdir(exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(index, f)
    return out_path


def load_bm25_index() -> BM25Index:
    path = Path(config.DATA_DIR) / config.BM25_INDEX_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable. Lancez d'abord: python -m retrieval.bm25_index"
        )
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_chunks_for_indexing() -> list[dict[str, Any]]:
    """BM25 n'a pas besoin des embeddings, donc on peut indexer directement
    depuis chunks.jsonl (sortie du chunking) plutôt que d'attendre
    chunks_embedded.jsonl -- utile si vous voulez lancer BM25 et les
    embeddings en parallèle."""
    path = Path(config.DATA_DIR) / config.CHUNKS_OUTPUT_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable. Lancez d'abord: python -m preprocessing.chunking"
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    chunks = load_chunks_for_indexing()
    print(f"[bm25] {len(chunks)} chunks à indexer")

    index = build_bm25_index(chunks)
    out_path = save_bm25_index(index)

    print(f"[bm25] index sauvegardé dans {out_path}")

    # petit sanity check
    if chunks:
        sample_query = chunks[0]["text"][:30]
        results = index.search(sample_query, top_k=3)
        print(f"[bm25] test rapide sur '{sample_query}...' -> {len(results)} résultat(s)")