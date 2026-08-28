import sys
from pathlib import Path
from typing import Any

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config


def _format_context(chunks: list[dict[str, Any]]) -> str:
    """Numérote chaque chunk et affiche ses métadonnées utiles avant son
    texte, pour que le LLM puisse à la fois citer le numéro ET s'appuyer
    sur le contexte (agent, date) si la question le demande."""
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        meta_line = f"(appel {meta.get('call_id', '?')}, agent {meta.get('agent_id', '?')}, " \
                    f"date {meta.get('call_date', '?')})"
        blocks.append(f"[{i}] {meta_line}\n{chunk['text']}")
    return "\n\n".join(blocks)


def build_answer_prompt(query: str, chunks: list[dict[str, Any]]) -> str:
    """Prompt pour répondre à une question en langage naturel à partir des
    chunks récupérés (cas d'usage principal de l'interface de chat)."""
    context = _format_context(chunks)
    return (
        f"Voici des extraits d'appels du centre d'appels, numérotés :\n\n"
        f"{context}\n\n"
        f"---\n\n"
        f"Question : {query}\n\n"
        f"Réponds à la question en te basant UNIQUEMENT sur les extraits "
        f"ci-dessus. Cite le(s) numéro(s) d'extrait entre crochets après "
        f"chaque affirmation, par exemple : \"le client s'est plaint de la "
        f"facturation [1][3]\". Si les extraits ne permettent pas de "
        f"répondre, dis-le clairement plutôt que de deviner."
    )


def build_call_summary_prompt(call_transcript: str) -> str:
    """Prompt pour résumer un appel individuel."""
    return (
        f"Voici la transcription complète d'un appel :\n\n"
        f"{call_transcript}\n\n"
        f"---\n\n"
        f"Résume cet appel en 2-3 phrases : qui a appelé, pourquoi, et "
        f"comment l'appel s'est terminé (résolu, refusé, suivi prévu...). "
        f"Sois factuel, ne rajoute rien qui n'est pas dans la transcription."
    )


def build_recurring_issues_prompt(call_summaries: list[dict[str, Any]]) -> str:
    """Prompt pour détecter les problèmes récurrents à partir d'un
    ensemble de résumés d'appels déjà générés (pas des transcriptions
    brutes -- trop long pour tenir dans le contexte au-delà de quelques
    dizaines d'appels)."""
    context = _format_context(call_summaries)
    return (
        f"Voici des résumés d'appels, numérotés :\n\n"
        f"{context}\n\n"
        f"---\n\n"
        f"Identifie les 3 à 5 problèmes ou motifs de plainte les plus "
        f"récurrents parmi ces appels. Pour chaque problème identifié, "
        f"indique combien d'extraits le mentionnent et cite leurs numéros. "
        f"Réponds sous forme de liste, un problème par ligne."
    )


def build_decomposition_prompt(query: str) -> str:
    """Décompose une question analytique en sous-questions de recherche
    plus ciblées. Format de sortie strict (une sous-question par ligne,
    préfixée par '- ') pour un parsing simple et fiable côté Python."""
    return (
        f"Question analytique posée par un superviseur de centre d'appels :\n"
        f"\"{query}\"\n\n"
        f"Cette question nécessite de chercher dans plusieurs appels pour "
        f"y répondre correctement. Décompose-la en 2 à 4 sous-questions de "
        f"recherche plus précises et complémentaires (par exemple par "
        f"thème, par type de problème). Réponds UNIQUEMENT avec une liste, "
        f"une sous-question par ligne, chaque ligne commençant par '- '. "
        f"Aucun autre texte."
    )


def build_reflection_prompt(query: str, sub_queries_done: list[str], n_chunks_found: int) -> str:
    """Demande au LLM si l'information rassemblée jusqu'ici suffit pour
    répondre, ou s'il faut chercher davantage. Format de sortie strict :
    soit "SUFFISANT", soit une liste de nouvelles sous-questions."""
    done_list = "\n".join(f"- {q}" for q in sub_queries_done)
    return (
        f"Question originale : \"{query}\"\n\n"
        f"Sous-questions déjà recherchées :\n{done_list}\n\n"
        f"{n_chunks_found} extraits d'appels ont été trouvés au total.\n\n"
        f"Est-ce suffisant pour répondre complètement à la question "
        f"originale ? Si oui, réponds UNIQUEMENT avec le mot \"SUFFISANT\". "
        f"Si non, propose 1 à 2 NOUVELLES sous-questions complémentaires "
        f"(pas de répétition des précédentes), une par ligne commençant "
        f"par '- '. Aucun autre texte."
    )


def build_agentic_synthesis_prompt(query: str, chunks: list[dict[str, Any]]) -> str:
    """Prompt de synthèse finale pour l'agent : plus orienté agrégation/
    analyse que build_answer_prompt, qui répond à une question ponctuelle
    simple."""
    context = _format_context(chunks)
    return (
        f"Voici des extraits d'appels rassemblés à partir de plusieurs "
        f"recherches complémentaires, numérotés :\n\n"
        f"{context}\n\n"
        f"---\n\n"
        f"Question analytique : {query}\n\n"
        f"Synthétise une réponse complète et structurée à cette question, "
        f"en t'appuyant UNIQUEMENT sur les extraits ci-dessus. Regroupe "
        f"les informations par thème si pertinent, cite les numéros "
        f"d'extraits qui justifient chaque point, et indique explicitement "
        f"si certains aspects de la question restent sans réponse dans le "
        f"contexte fourni."
    )


def build_recommendations_prompt(call_summaries: list[dict[str, Any]], agent_id: str | None = None) -> str:
    """Prompt pour générer des recommandations d'amélioration, optionnellement
    ciblées sur un agent précis."""
    context = _format_context(call_summaries)
    scope = f"pour l'agent {agent_id}" if agent_id else "pour l'équipe"
    return (
        f"Voici des résumés d'appels {scope}, numérotés :\n\n"
        f"{context}\n\n"
        f"---\n\n"
        f"En te basant uniquement sur ces extraits, propose 2 à 4 "
        f"recommandations concrètes d'amélioration. Justifie chaque "
        f"recommandation en citant les numéros d'extraits qui l'illustrent."
    )


# ---------------------------------------------------------------------------
# Prompts d'évaluation (evaluation/ragas_eval.py) — LLM-as-judge
# Chaque prompt exige une sortie JSON stricte : {"score": 0.0-1.0, "reason": "..."}
# pour un parsing fiable côté Python, sans dépendre d'une librairie externe.
# ---------------------------------------------------------------------------
_JSON_INSTRUCTION = (
    'Réponds UNIQUEMENT avec un objet JSON valide de la forme '
    '{"score": <nombre entre 0 et 1>, "reason": "<justification en une phrase>"}. '
    "Aucun autre texte avant ou après."
)


def build_faithfulness_eval_prompt(answer: str, context_texts: list[str]) -> str:
    """Mesure si CHAQUE affirmation de la réponse est bien soutenue par le
    contexte fourni (pas d'invention/hallucination)."""
    context = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(context_texts))
    return (
        f"Contexte fourni au système :\n{context}\n\n"
        f"Réponse générée par le système :\n{answer}\n\n"
        f"Évalue la fidélité (faithfulness) de cette réponse : est-ce que "
        f"CHAQUE affirmation de la réponse est directement soutenue par le "
        f"contexte ci-dessus ? Un score de 1.0 signifie qu'aucune "
        f"information n'est inventée ; 0.0 signifie que la réponse "
        f"contredit ou invente des informations absentes du contexte.\n\n"
        f"{_JSON_INSTRUCTION}"
    )


def build_answer_relevancy_eval_prompt(query: str, answer: str) -> str:
    """Mesure si la réponse traite effectivement la question posée (et pas
    un sujet à côté, même si elle est par ailleurs correcte)."""
    return (
        f"Question posée : {query}\n\n"
        f"Réponse générée : {answer}\n\n"
        f"Évalue la pertinence de cette réponse par rapport à la question : "
        f"répond-elle directement à ce qui a été demandé, sans s'égarer sur "
        f"un sujet différent ni rester trop vague ? 1.0 = parfaitement "
        f"pertinente et ciblée ; 0.0 = ne répond pas du tout à la question.\n\n"
        f"{_JSON_INSTRUCTION}"
    )


def build_context_precision_eval_prompt(query: str, context_texts: list[str]) -> str:
    """Mesure la proportion des chunks récupérés qui sont réellement
    utiles pour répondre à la question (peu de bruit dans le retrieval)."""
    context = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(context_texts))
    return (
        f"Question : {query}\n\n"
        f"Extraits récupérés par le système de recherche :\n{context}\n\n"
        f"Évalue la précision du retrieval : quelle proportion de ces "
        f"extraits est réellement pertinente pour répondre à la question "
        f"(par opposition à du bruit sans rapport) ? 1.0 = tous les "
        f"extraits sont pertinents ; 0.0 = aucun ne l'est.\n\n"
        f"{_JSON_INSTRUCTION}"
    )


def build_context_recall_eval_prompt(query: str, ground_truth: str, context_texts: list[str]) -> str:
    """Mesure si le contexte récupéré contient TOUTE l'information
    nécessaire pour produire la réponse de référence (pas d'info
    manquante côté retrieval)."""
    context = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(context_texts))
    return (
        f"Question : {query}\n\n"
        f"Réponse de référence (attendue) : {ground_truth}\n\n"
        f"Extraits récupérés par le système de recherche :\n{context}\n\n"
        f"Évalue le rappel du retrieval : est-ce que les extraits ci-dessus "
        f"contiennent TOUTE l'information nécessaire pour produire la "
        f"réponse de référence ? 1.0 = toute l'information nécessaire est "
        f"présente ; 0.0 = l'information manque complètement.\n\n"
        f"{_JSON_INSTRUCTION}"
    )