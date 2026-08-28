"""
Recherche hybride : combine la recherche dense (Qdrant, sens sémantique)
et la recherche lexicale (BM25, mots-clés exacts) via Reciprocal Rank
Fusion (RRF).

Pourquoi RRF plutôt que de mélanger les scores bruts : les scores de
similarité cosinus (Qdrant, entre -1 et 1) et les scores BM25 (échelle
arbitraire, dépend du corpus) ne sont pas comparables directement. RRF
ignore les scores et ne regarde que le RANG de chaque document dans
chaque liste, ce qui évite ce problème de normalisation :

    RRF_score(doc) = somme sur chaque système de retrieval de 1 / (k + rang(doc))

Un document bien classé par les deux systèmes remonte fortement ; un
document trouvé par un seul système reste présent mais moins haut.

Usage:
    python -m retrieval.hybrid_search "votre question ici"
"""
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config
from embeddings.embedding_model import embed_query
from retrieval.Bm25_index import load_bm25_index
from vectorstore import qdrant as vs


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = config.RRF_K
) -> list[tuple[str, float]]:
    """Fusionne plusieurs listes classées de chunk_id en une seule liste
    triée par score RRF décroissant.

    `rankings` = liste de listes de chunk_id, chaque sous-liste déjà
    triée du plus pertinent au moins pertinent pour un système donné
    (ex: [dense_ranking, sparse_ranking])."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def hybrid_search(
    query_text: str,
    top_k: int = config.HYBRID_FINAL_TOP_K,
    where: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Recherche hybride complète : embed la requête, interroge Qdrant et
    BM25 en parallèle, fusionne par RRF, et renvoie les top_k chunks avec
    leur texte et métadonnées.

    `where` filtre uniquement le côté dense (Qdrant) au moment de la
    requête -- si un chunk matché seulement par BM25 ne respecte pas le
    filtre, il est éliminé après coup une fois ses métadonnées récupérées.
    """
    # --- 1. Recherche dense (Qdrant) ---
    query_vector = embed_query(query_text)
    dense_hits = vs.query(query_vector, n_results=config.HYBRID_DENSE_TOP_K, where=where)
    dense_ranking = [h["chunk_id"] for h in dense_hits]
    dense_lookup = {h["chunk_id"]: {"text": h["text"], "metadata": h["metadata"]} for h in dense_hits}

    # --- 2. Recherche lexicale (BM25) ---
    bm25_index = load_bm25_index()
    sparse_hits = bm25_index.search(query_text, top_k=config.HYBRID_SPARSE_TOP_K)
    sparse_ranking = [h["chunk_id"] for h in sparse_hits]

    # --- 3. Fusion RRF ---
    fused = reciprocal_rank_fusion([dense_ranking, sparse_ranking])

    # --- 4. Récupération des métadonnées manquantes ---
    # Un chunk trouvé par BM25 mais absent du top-k dense n'a pas encore
    # de métadonnées -> on va les chercher directement par id dans Qdrant.
    missing_ids = [cid for cid, _ in fused if cid not in dense_lookup]
    fetched = vs.retrieve_by_ids(missing_ids) if missing_ids else {}

    # --- 5. Construction des résultats finaux (+ filtre post-hoc si `where`) ---
    results = []
    for chunk_id, rrf_score in fused:
        info = dense_lookup.get(chunk_id) or fetched.get(chunk_id)
        if info is None:
            continue  # chunk supprimé de l'index entre temps, on ignore

        if where and not _metadata_matches(info["metadata"], where):
            continue

        results.append({
            "chunk_id": chunk_id,
            "text": info["text"],
            "metadata": info["metadata"],
            "rrf_score": rrf_score,
            "found_by": _found_by(chunk_id, dense_ranking, sparse_ranking),
        })
        if len(results) >= top_k:
            break

    return results


def _found_by(chunk_id: str, dense_ranking: list[str], sparse_ranking: list[str]) -> str:
    in_dense = chunk_id in dense_ranking
    in_sparse = chunk_id in sparse_ranking
    if in_dense and in_sparse:
        return "both"
    return "dense" if in_dense else "sparse"


def _metadata_matches(metadata: dict[str, Any], where: dict[str, Any]) -> bool:
    """Réplique en Python la même sémantique de filtre que
    vectorstore/qdrant.py::_build_filter, pour le filtrage post-hoc des
    chunks trouvés uniquement par BM25."""
    if "$and" in where:
        return all(_metadata_matches(metadata, cond) for cond in where["$and"])
    return all(metadata.get(k) == v for k, v in where.items())


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "problème de facturation"
    print(f"[hybrid_search] requête : {query!r}\n")

    results = hybrid_search(query, top_k=5)
    for r in results:
        print(f"  [{r['found_by']:6s}] rrf={r['rrf_score']:.4f}  {r['chunk_id']}")
        print(f"           {r['text'][:80]!r}")