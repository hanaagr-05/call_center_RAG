import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config
from llm.ollama import generate
from rag.prompts import build_answer_prompt
from retrieval.reranker import search_and_rerank


def answer_question(
    query: str,
    where: dict[str, Any] | None = None,
    top_k: int = config.RERANK_TOP_K,
) -> dict[str, Any]:
    """Pipeline complet pour répondre à une question. Retourne la réponse
    ET les chunks utilisés (pour affichage des sources dans l'UI, et pour
    l'évaluation RAGAS plus tard -- on a besoin de savoir quel contexte a
    réellement été fourni au LLM)."""
    chunks = search_and_rerank(query, where=where, rerank_top_k=top_k)

    if not chunks:
        return {
            "query": query,
            "answer": "Aucun extrait pertinent n'a été trouvé pour répondre à cette question.",
            "sources": [],
        }

    prompt = build_answer_prompt(query, chunks)
    answer = generate(prompt, system=config.ANSWER_SYSTEM_PROMPT)

    return {
        "query": query,
        "answer": answer,
        "sources": [
            {
                "rank": i + 1,
                "chunk_id": c["chunk_id"],
                "call_id": c["metadata"].get("call_id"),
                "agent_id": c["metadata"].get("agent_id"),
                "rerank_score": c.get("rerank_score"),
                "text_preview": c["text"][:150],
            }
            for i, c in enumerate(chunks)
        ],
    }


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "quels sont les problèmes de facturation évoqués ?"
    result = answer_question(query)

    print(f"Question : {result['query']}\n")
    print(f"Réponse :\n{result['answer']}\n")
    print("Sources utilisées :")
    for s in result["sources"]:
        print(f"  [{s['rank']}] {s['chunk_id']} (appel {s['call_id']}, agent {s['agent_id']}) "
              f"score={s['rerank_score']:.3f}")
        print(f"      {s['text_preview']!r}")