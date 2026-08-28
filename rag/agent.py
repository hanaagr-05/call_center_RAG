import sys
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import StateGraph, END

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config
from llm.ollama import generate
from rag.prompts import (
    build_decomposition_prompt,
    build_reflection_prompt,
    build_agentic_synthesis_prompt,
)
from retrieval.reranker import search_and_rerank


class AgentState(TypedDict):
    query: str
    where: dict[str, Any] | None
    sub_queries: list[str]           # toutes les sous-questions générées jusqu'ici
    processed_sub_queries: list[str]  # celles déjà recherchées
    collected_chunks: dict[str, dict[str, Any]]  # dédupliqué par chunk_id
    iteration: int
    should_continue: bool
    final_answer: str | None


def _parse_bullet_list(text: str) -> list[str]:
    """Parse une réponse LLM au format '- item\\n- item...' en liste de
    chaînes, en ignorant les lignes vides ou mal formées."""
    lines = []
    for line in text.strip().splitlines():
        line = line.strip()
        if line.startswith("- "):
            lines.append(line[2:].strip())
        elif line.startswith("-"):
            lines.append(line[1:].strip())
    return [l for l in lines if l]


# ---------------------------------------------------------------------------
# Nœuds du graphe
# ---------------------------------------------------------------------------
def plan_node(state: AgentState) -> dict[str, Any]:
    """Décompose la question originale en sous-questions de recherche."""
    prompt = build_decomposition_prompt(state["query"])
    response = generate(prompt)
    sub_queries = _parse_bullet_list(response)

    if not sub_queries:
        # sécurité : si le LLM n'a pas respecté le format, on retombe sur
        # la question originale telle quelle plutôt que de planter.
        sub_queries = [state["query"]]

    return {"sub_queries": sub_queries}


def retrieve_node(state: AgentState) -> dict[str, Any]:
    """Recherche pour chaque sous-question pas encore traitée, et fusionne
    les résultats dans collected_chunks (dédupliqué par chunk_id)."""
    collected = dict(state["collected_chunks"])
    processed = list(state["processed_sub_queries"])

    pending = [q for q in state["sub_queries"] if q not in processed]
    for sub_query in pending:
        results = search_and_rerank(
            sub_query,
            where=state["where"],
            rerank_top_k=config.AGENT_CHUNKS_PER_SUBQUERY,
        )
        for chunk in results:
            collected[chunk["chunk_id"]] = chunk  # dédup naturelle par clé
        processed.append(sub_query)

    return {
        "collected_chunks": collected,
        "processed_sub_queries": processed,
        "iteration": state["iteration"] + 1,
    }


def reflect_node(state: AgentState) -> dict[str, Any]:
    """Décide si l'information rassemblée suffit, ou s'il faut de
    nouvelles sous-questions. Plafonné par AGENT_MAX_ITERATIONS pour
    éviter toute boucle infinie, même si le LLM ne répond jamais
    "SUFFISANT"."""
    if state["iteration"] >= config.AGENT_MAX_ITERATIONS:
        return {"should_continue": False}
    if len(state["collected_chunks"]) >= config.AGENT_MAX_CHUNKS_TOTAL:
        return {"should_continue": False}

    prompt = build_reflection_prompt(
        state["query"], state["processed_sub_queries"], len(state["collected_chunks"])
    )
    response = generate(prompt)

    if "SUFFISANT" in response.upper():
        return {"should_continue": False}

    new_sub_queries = _parse_bullet_list(response)
    if not new_sub_queries:
        return {"should_continue": False}  # réponse mal formée -> on s'arrête plutôt que boucler

    return {
        "should_continue": True,
        "sub_queries": state["sub_queries"] + new_sub_queries,
    }


def synthesize_node(state: AgentState) -> dict[str, Any]:
    """Génère la réponse finale à partir de tous les chunks rassemblés."""
    chunks = list(state["collected_chunks"].values())
    if not chunks:
        return {"final_answer": "Aucune information trouvée pour répondre à cette question."}

    prompt = build_agentic_synthesis_prompt(state["query"], chunks)
    answer = generate(prompt, system=config.ANSWER_SYSTEM_PROMPT)
    return {"final_answer": answer}


def _route_after_reflect(state: AgentState) -> str:
    return "retrieve" if state["should_continue"] else "synthesize"


# ---------------------------------------------------------------------------
# Construction du graphe
# ---------------------------------------------------------------------------
def build_agent_graph():
    graph = StateGraph(AgentState)
    graph.add_node("plan", plan_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "retrieve")
    graph.add_edge("retrieve", "reflect")
    graph.add_conditional_edges("reflect", _route_after_reflect, {
        "retrieve": "retrieve",
        "synthesize": "synthesize",
    })
    graph.add_edge("synthesize", END)

    return graph.compile()


def run_agent(query: str, where: dict[str, Any] | None = None) -> dict[str, Any]:
    """Point d'entrée principal : lance l'agent sur une question
    analytique et retourne la réponse + les sources utilisées."""
    app = build_agent_graph()
    initial_state: AgentState = {
        "query": query,
        "where": where,
        "sub_queries": [],
        "processed_sub_queries": [],
        "collected_chunks": {},
        "iteration": 0,
        "should_continue": True,
        "final_answer": None,
    }

    final_state = app.invoke(initial_state)

    return {
        "query": query,
        "answer": final_state["final_answer"],
        "sub_queries_used": final_state["processed_sub_queries"],
        "n_chunks_used": len(final_state["collected_chunks"]),
        "iterations": final_state["iteration"],
    }


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "quels sont les problèmes récurrents ce mois-ci ?"
    result = run_agent(query)

    print(f"Question : {result['query']}")
    print(f"Sous-questions utilisées ({result['iterations']} itération(s)) :")
    for q in result["sub_queries_used"]:
        print(f"  - {q}")
    print(f"\n{result['n_chunks_used']} chunks rassemblés au total.\n")
    print(f"Réponse :\n{result['answer']}")