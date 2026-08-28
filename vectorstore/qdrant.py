import json
import sys
import uuid
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config

_client = None

# Espace de noms fixe pour générer des UUID déterministes à partir des
# chunk_id (même chunk_id -> toujours le même UUID -> upsert cohérent).
_UUID_NAMESPACE = uuid.UUID("6f9619ff-8b86-d011-b42d-00cf4fc964ff")

_EXCLUDED_FROM_PAYLOAD = {"chunk_id", "text", "embedding"}


def _chunk_id_to_point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_UUID_NAMESPACE, chunk_id))


def get_client():
    global _client
    if _client is None:
        from qdrant_client import QdrantClient
        Path(config.QDRANT_PERSIST_DIR).parent.mkdir(parents=True, exist_ok=True)
        _client = QdrantClient(path=config.QDRANT_PERSIST_DIR)
    return _client


def close_client():
    """Ferme proprement le client Qdrant local. À appeler explicitement en
    fin de script (le mode local verrouille le dossier data/qdrant_db tant
    que le client est ouvert -- un autre process/script ne pourra pas y
    accéder sinon)."""
    global _client
    if _client is not None:
        _client.close()
        _client = None


def ensure_collection(vector_size: int, collection_name: str = config.QDRANT_COLLECTION_NAME):
    from qdrant_client.models import Distance, VectorParams

    client = get_client()
    distance_map = {"cosine": Distance.COSINE, "dot": Distance.DOT, "euclid": Distance.EUCLID}

    if not client.collection_exists(collection_name):
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=distance_map[config.QDRANT_DISTANCE]),
        )
    return client


def _build_payload(chunk: dict[str, Any]) -> dict[str, Any]:
    """Construit le payload Qdrant à partir d'un chunk. Contrairement à
    Chroma, les listes/dicts sont acceptés tels quels."""
    payload = {"chunk_id": chunk["chunk_id"]}  # gardé pour retrouver l'id d'origine
    for key, value in chunk.items():
        if key in _EXCLUDED_FROM_PAYLOAD:
            continue
        payload[key] = value
    return payload


def upsert_chunks(chunks: list[dict[str, Any]], collection_name: str = config.QDRANT_COLLECTION_NAME,
                   batch_size: int = 256) -> int:
    from qdrant_client.models import PointStruct

    if not chunks:
        return 0

    vector_size = len(chunks[0]["embedding"])
    client = ensure_collection(vector_size, collection_name)

    total = 0
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        points = [
            PointStruct(
                id=_chunk_id_to_point_id(c["chunk_id"]),
                vector=c["embedding"],
                payload=_build_payload(c),
            )
            for c in batch
        ]
        client.upsert(collection_name=collection_name, points=points)
        total += len(batch)
    return total


def _build_filter(where: dict[str, Any] | None):
    """Convertit un dict de filtre simple (même format que l'ancien module
    Chroma) en objet Filter Qdrant.

    Supporte :
        {"agent_id": "agent_A"}
        {"$and": [{"chunk_type": "child"}, {"call_status": "conversation"}]}
    """
    if not where:
        return None

    from qdrant_client.models import FieldCondition, Filter, MatchValue

    def _condition(key: str, value: Any) -> FieldCondition:
        return FieldCondition(key=key, match=MatchValue(value=value))

    if "$and" in where:
        conditions = [_condition(k, v) for cond in where["$and"] for k, v in cond.items()]
        return Filter(must=conditions)

    conditions = [_condition(k, v) for k, v in where.items()]
    return Filter(must=conditions)


def query(query_embedding: list[float], n_results: int = 10,
          where: dict[str, Any] | None = None,
          collection_name: str = config.QDRANT_COLLECTION_NAME) -> list[dict[str, Any]]:
    """Recherche par similarité, avec filtrage optionnel par métadonnées."""
    client = get_client()
    qfilter = _build_filter(where)

    results = client.query_points(
        collection_name=collection_name,
        query=query_embedding,
        limit=n_results,
        query_filter=qfilter,
        with_payload=True,
    )

    hits = []
    for point in results.points:
        payload = dict(point.payload)
        chunk_id = payload.pop("chunk_id", str(point.id))
        text = payload.pop("text", "")
        hits.append({
            "chunk_id": chunk_id,
            "text": text,
            "metadata": payload,
            "similarity": point.score,  # avec Distance.COSINE, le score EST la similarité cosinus
        })
    return hits


def retrieve_by_ids(chunk_ids: list[str], collection_name: str = config.QDRANT_COLLECTION_NAME) -> dict[str, dict[str, Any]]:
    """Récupère texte + métadonnées pour une liste de chunk_id précis
    (pas une recherche par similarité). Utile en recherche hybride pour un
    chunk trouvé par BM25 mais absent du top-k dense -- on va chercher ses
    métadonnées directement par id plutôt que de le laisser sans contexte.

    Retourne un dict {chunk_id: {"text":..., "metadata":...}}, avec les
    chunk_id introuvables simplement absents du résultat."""
    if not chunk_ids:
        return {}

    client = get_client()
    point_ids = [_chunk_id_to_point_id(cid) for cid in chunk_ids]
    points = client.retrieve(collection_name=collection_name, ids=point_ids, with_payload=True)

    result = {}
    for point in points:
        payload = dict(point.payload)
        chunk_id = payload.pop("chunk_id", str(point.id))
        text = payload.pop("text", "")
        result[chunk_id] = {"text": text, "metadata": payload}
    return result


def collection_stats(collection_name: str = config.QDRANT_COLLECTION_NAME) -> dict[str, Any]:
    client = get_client()
    if not client.collection_exists(collection_name):
        return {"name": collection_name, "count": 0}
    info = client.get_collection(collection_name)
    return {"name": collection_name, "count": info.points_count}


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------
def load_embedded_chunks() -> list[dict[str, Any]]:
    path = Path(config.DATA_DIR) / "chunks_embedded.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} introuvable. Lancez d'abord: python -m embeddings.embedding_model"
        )
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


if __name__ == "__main__":
    chunks = load_embedded_chunks()
    print(f"[vectorstore] {len(chunks)} chunks à indexer")

    n_inserted = upsert_chunks(chunks)
    stats = collection_stats()

    print(f"[vectorstore] {n_inserted} chunks insérés dans la collection '{stats['name']}'")
    print(f"[vectorstore] taille totale de la collection : {stats['count']}")
    close_client()