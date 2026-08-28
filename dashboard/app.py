import sys
from datetime import date, timedelta
from pathlib import Path

import requests
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config

API_BASE = f"http://localhost:{config.API_PORT}"

st.set_page_config(page_title="Call Center RAG", layout="wide")


def _api_get(path: str, **params):
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=30)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.RequestException as e:
        return None, str(e)


def _api_post(path: str, json_body: dict, timeout: int = 120):
    try:
        r = requests.post(f"{API_BASE}{path}", json=json_body, timeout=timeout)
        r.raise_for_status()
        return r.json(), None
    except requests.exceptions.RequestException as e:
        return None, str(e)


# ---------------------------------------------------------------------------
# Barre latérale : statut de l'API
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("📞 Call Center RAG")
    health, err = _api_get("/health")
    if err:
        st.error(f"API injoignable sur {API_BASE}\n\nLancez : `uvicorn api.main:app --port {config.API_PORT}`")
        st.stop()
    if health["ollama_available"]:
        st.success("Ollama connecté")
    else:
        st.warning("Ollama non disponible — les questions échoueront")

    st.divider()
    agent_filter = st.text_input("Filtrer par agent_id (optionnel)")
    status_filter = st.selectbox("Filtrer par statut d'appel", ["", "conversation", "voicemail", "empty"])

tab_chat, tab_kpi, tab_reports = st.tabs(["💬 Questions", "📊 KPI", "📄 Rapports"])


# ---------------------------------------------------------------------------
# Onglet Chat
# ---------------------------------------------------------------------------
with tab_chat:
    st.subheader("Poser une question sur les appels")
    mode = st.radio(
        "Type de question",
        ["Question simple", "Question analytique (agrégation multi-appels)"],
        horizontal=True,
    )
    query = st.text_area("Votre question", placeholder="Quels sont les problèmes de facturation évoqués ?")

    if st.button("Envoyer", type="primary") and query:
        body = {"question": query}
        if agent_filter:
            body["agent_id"] = agent_filter
        if status_filter:
            body["call_status"] = status_filter

        endpoint = "/ask/analytical" if "analytique" in mode else "/ask"
        with st.spinner("Recherche et génération en cours..."):
            result, err = _api_post(endpoint, body)

        if err:
            st.error(f"Erreur : {err}")
        else:
            st.markdown("### Réponse")
            if result.get("cached"):
                st.caption("↻ réponse servie depuis le cache")
            st.write(result["answer"])

            if "sources" in result:
                with st.expander(f"Sources utilisées ({len(result['sources'])})"):
                    for s in result["sources"]:
                        st.markdown(f"**[{s['rank']}]** appel `{s['call_id']}` — agent `{s['agent_id']}` "
                                    f"(score={s['rerank_score']:.3f})")
                        st.caption(s["text_preview"])
            elif "sub_queries_used" in result:
                with st.expander(f"Sous-questions utilisées ({result['iterations']} itération(s))"):
                    for sq in result["sub_queries_used"]:
                        st.markdown(f"- {sq}")
                    st.caption(f"{result['n_chunks_used']} extraits rassemblés au total")


# ---------------------------------------------------------------------------
# Onglet KPI
# ---------------------------------------------------------------------------
with tab_kpi:
    st.subheader("Indicateurs de performance")
    col1, col2 = st.columns(2)
    start_date = col1.date_input("Du", value=date.today() - timedelta(days=30))
    end_date = col2.date_input("Au", value=date.today())

    kpis, err = _api_get("/kpis", start=start_date.isoformat(), end=end_date.isoformat())
    if err:
        st.error(f"Erreur : {err}")
    elif kpis["n_calls"] == 0:
        st.info("Aucun appel sur cette période.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Appels totaux", kpis["n_calls"])
        c2.metric("Taux de contact", f"{kpis['contact_rate']*100:.0f}%")
        c3.metric("Durée moy. (s)", kpis["avg_duration_seconds"])
        c4.metric("Tours moy. / conversation", kpis["avg_turns_per_conversation"])

        st.markdown("#### Répartition par statut")
        st.bar_chart(kpis["status_breakdown"])

        st.markdown("#### Par agent")
        st.dataframe(kpis["per_agent"], use_container_width=True)


# ---------------------------------------------------------------------------
# Onglet Rapports
# ---------------------------------------------------------------------------
with tab_reports:
    st.subheader("Rapports générés")
    report_type = st.radio("Type de rapport", ["Quotidien", "Hebdomadaire"], horizontal=True)

    if report_type == "Quotidien":
        report_date = st.date_input("Date", value=date.today())
        if st.button("Générer le rapport"):
            with st.spinner("Génération en cours (peut prendre du temps, plusieurs appels LLM)..."):
                report, err = _api_get(f"/reports/daily/{report_date.isoformat()}")
    else:
        week_start = st.date_input("Début de semaine", value=date.today() - timedelta(days=date.today().weekday()))
        if st.button("Générer le rapport"):
            with st.spinner("Génération en cours (peut prendre du temps, plusieurs appels LLM)..."):
                report, err = _api_get(f"/reports/weekly/{week_start.isoformat()}")

    if "report" in dir() and report:
        if err:
            st.error(f"Erreur : {err}")
        elif report["kpis"]["n_calls"] == 0:
            st.info("Aucun appel sur cette période.")
        else:
            st.markdown("#### KPI")
            st.json(report["kpis"])
            st.markdown("#### Problèmes récurrents")
            st.write(report["recurring_issues"])
            st.markdown("#### Recommandations")
            st.write(report["recommendations"])