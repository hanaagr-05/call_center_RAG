"""
Reranking par cross-encoder : second étage de précision appliqué au
top-k retourné par retrieval/hybrid_search.py.

Différence avec la recherche hybride : Qdrant et BM25 comparent la
requête et chaque document de façon INDÉPENDANTE (chacun est réduit à un
vecteur ou un score, calculés séparément, puis comparés). Un cross-encoder
prend la requête ET le document ENSEMBLE en entrée et produit un score
de pertinence direct -- plus lent (il faut refaire un passage du modèle
pour chaque paire requête/document), mais bien plus précis, car il peut
capturer des interactions fines entre les deux textes qu'une simple
similarité de vecteurs précalculés ne voit pas.

C'est pour ça qu'on ne l'applique JAMAIS sur tout le corpus (trop lent),
seulement sur les ~10-20 candidats déjà filtrés par la recherche hybride.

Usage:
    python -m retrieval.reranker "votre question ici"
"""
import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config

_reranker = None


def get_reranker():
    """Charge (une seule fois) le modèle de reranking configuré."""
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        print(f"[reranker] chargement de {config.RERANKER_MODEL_NAME} "
              f"sur {config.RERANKER_DEVICE} (premier appel, peut prendre du temps)...")
        _reranker = CrossEncoder(config.RERANKER_MODEL_NAME, device=config.RERANKER_DEVICE)
    return _reranker


def rerank(
    query: str,
    candidates: list[dict[str, Any]],
    top_k: int = config.RERANK_TOP_K,
) -> list[dict[str, Any]]:
    """Réordonne une liste de candidats (sortie de hybrid_search) selon un
    score de pertinence cross-encoder, et ne garde que les top_k.

    Chaque candidat doit avoir un champ "text". Le résultat ajoute un
    champ "rerank_score" à chaque candidat gardé, et les trie du plus au
    moins pertinent."""
    if not candidates:
        return []

    model = get_reranker()
    pairs = [(query, c["text"]) for c in candidates]
    scores = model.predict(pairs)

    for candidate, score in zip(candidates, scores):
        candidate["rerank_score"] = float(score)

    reranked = sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)
    return reranked[:top_k]


def search_and_rerank(
    query: str,
    where: dict[str, Any] | None = None,
    hybrid_top_k: int = config.HYBRID_FINAL_TOP_K,
    rerank_top_k: int = config.RERANK_TOP_K,
) -> list[dict[str, Any]]:
    """Pipeline complet : recherche hybride puis reranking. C'est cette
    fonction que le reste du système (agent, génération) doit appeler --
    hybrid_search seule ne devrait plus être utilisée directement une fois
    le reranker en place."""
    from retrieval.hybrid_search import hybrid_search

    candidates = hybrid_search(query, top_k=hybrid_top_k, where=where)
    return rerank(query, candidates, top_k=rerank_top_k)


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "problème de facturation"
    print(f"[reranker] requête : {query!r}\n")

    results = search_and_rerank(query)
    for r in results:
        print(f"  rerank={r['rerank_score']:.4f}  rrf={r['rrf_score']:.4f}  "
              f"[{r['found_by']}]  {r['chunk_id']}")
        print(f"           {r['text'][:80]!r}")