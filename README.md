# RAG Call Center Analysis

Système RAG (Retrieval-Augmented Generation) avancé pour l'analyse intelligente
de transcriptions d'appels d'un centre d'appels : recherche hybride, agent
multi-étapes pour les questions analytiques, résumés et rapports automatiques,
API REST et dashboard.

Projet personnel, développé en solo, sur un corpus de ~4 158 appels stockés
en MySQL (français / anglais / arabe tunisien, souvent mélangés dans un même
appel).

## Sommaire

- [Architecture](#architecture)
- [Stack technique](#stack-technique)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Structure du projet](#structure-du-projet)
- [État d'avancement](#état-davancement)

## Architecture

```
MySQL (calls)
   │  colonnes brutes uniquement (id, agent_id, transcript, duration, dates)
   │  -- les colonnes d'analyse pré-existantes (sentiment, résumé...) sont
   │     volontairement ignorées : ce projet génère sa propre analyse.
   ▼
Ingestion (database/mysql.py)
   ▼
Nettoyage (preprocessing/cleaning.py)
   │  classification empty / voicemail / conversation
   │  détection de langue fr/en/ar (Unicode + langdetect)
   │  anonymisation PII
   ▼
Chunking speaker-aware parent-child (preprocessing/chunking.py)
   ▼
   ├─► Embeddings BGE-M3 (embeddings/embedding_model.py) ─► Qdrant (vectorstore/qdrant.py)
   └─► Index lexical (retrieval/bm25_index.py)

Question utilisateur
   ▼
Recherche hybride + RRF (retrieval/hybrid_search.py)
   ▼
Reranking cross-encoder (retrieval/reranker.py)
   ▼
   ├─► rag/chain.py    : question simple, 1 passe de retrieval
   └─► rag/agent.py    : question analytique, agent LangGraph
                          (décompose → cherche → réfléchit → boucle → synthétise)
   ▼
LLM local Ollama (llm/ollama.py) + prompts sourcés (rag/prompts.py)
   ▼
   ├─► analysis/  (résumés, KPI, problèmes récurrents, recommandations)
   ├─► reports/   (rapports quotidiens / hebdomadaires)
   ├─► api/       (FastAPI — seul processus à ouvrir Qdrant)
   └─► dashboard/ (Streamlit — parle à l'API en HTTP)
```

## Stack technique

| Composant | Technologie | Pourquoi |
|---|---|---|
| Base source | MySQL | Déjà en place, colonnes brutes uniquement |
| Embeddings | BGE-M3 (sentence-transformers) | Multilingue fr/en/ar |
| Base vectorielle | Qdrant (mode local, sans serveur) | Filtrage natif, gratuit, listes en métadonnées |
| Recherche lexicale | BM25 (rank_bm25) | Complète les embeddings sur les termes exacts |
| Fusion | Reciprocal Rank Fusion (RRF) | Combine dense + lexical sans normaliser les scores |
| Reranking | Cross-encoder BGE-reranker | Précision fine sur le top-20 |
| Orchestration agentique | LangGraph | Décomposition + boucle de réflexion pour les questions analytiques |
| LLM | Ollama (local) | Gratuit, données jamais envoyées à un tiers |
| API | FastAPI | Endpoints REST, cache et logs intégrés |
| Dashboard | Streamlit | Chat + KPI + rapports |
| Évaluation | ⏳ en cours (voir [État d'avancement](#état-davancement)) | |

## Installation

### Prérequis

- Python 3.11 ou 3.12 recommandé (évite les problèmes de wheels manquants de 3.14)
- MySQL en cours d'exécution, avec la table `calls`
- [Ollama](https://ollama.com) installé, avec un modèle téléchargé :
  ```bash
  ollama pull llama3.1
  ```

### Mise en place

```bash
git clone <votre-repo>
cd rag_call_analysis

pip install -r requirements.txt

cp .env.example .env
# éditer .env avec vos vrais identifiants MySQL
```

`.env` n'est jamais commit (voir `.gitignore`) — seul `.env.example` (sans
secrets) est versionné.

## Utilisation

### 1. Indexation complète

```bash
python main.py --skip-llm   # ingestion, cleaning, chunking, embeddings, Qdrant, BM25
```

Retirez `--skip-llm` une fois Ollama vérifié disponible pour un enchaînement
complet en une commande (le script vérifie MySQL et Ollama avant de démarrer).

### 2. Étape par étape (si besoin de déboguer une étape précise)

```bash
python -m database.mysql
python -m preprocessing.cleaning
python -m preprocessing.chunking
python -m retrieval.bm25_index
python -m embeddings.embedding_model
python -m vectorstore.qdrant
```

### 3. Interroger le système en ligne de commande

```bash
python -m retrieval.hybrid_search "problème de facturation"
python -m retrieval.reranker "problème de facturation"
python -m rag.chain "pourquoi le client a raccroché ?"
python -m rag.agent "quels sont les problèmes récurrents ce mois-ci ?"
```

### 4. Résumés, KPI, rapports

```bash
python -m analysis.summaries          # résumé de chaque appel (nécessaire avant problems/recommendations)
python -m analysis.kpis
python -m analysis.problems
python -m analysis.recommendations [agent_id]
python -m reports.daily 2026-08-01
python -m reports.weekly 2026-08-01
```

### 5. API + Dashboard (deux terminaux)

```bash
# terminal 1
uvicorn api.main:app --reload --port 8000

# terminal 2
streamlit run dashboard/app.py
```

Le dashboard s'ouvre sur `http://localhost:8501`, avec 3 onglets : Questions
(chat simple/analytique), KPI, Rapports.

⚠️ **Qdrant en mode local ne supporte qu'un seul processus à la fois** sur
`data/qdrant_db`. Ne lancez pas un script `python -m rag.chain` en même temps
que l'API — arrêtez l'un avant de lancer l'autre.

## Structure du projet

```
config/          configuration centralisée (.env, schéma MySQL, tous les paramètres)
database/        ingestion MySQL
preprocessing/   nettoyage, classification, détection de langue, chunking
embeddings/      BGE-M3
vectorstore/     Qdrant (local)
retrieval/       BM25, recherche hybride (RRF), reranking
llm/             client Ollama
rag/             prompts, chaîne simple, agent LangGraph
analysis/        résumés, KPI, problèmes récurrents, recommandations
reports/         rapports quotidiens / hebdomadaires
monitoring/      logs de requêtes, cache disque
evaluation/      jeu de test annoté + évaluation (RAGAS — en cours, voir ci-dessous)
api/             API FastAPI
dashboard/       dashboard Streamlit
tests/           tests unitaires
docs/            journal de bord, décisions techniques, métriques
main.py          orchestrateur du pipeline d'indexation complet
```

## État d'avancement

**Terminé et testé :**
ingestion, nettoyage/classification, chunking, embeddings, Qdrant, BM25,
recherche hybride + RRF, reranking, agent LangGraph, résumés/KPI/problèmes/
recommandations, rapports, monitoring (logs + cache), API FastAPI, dashboard
Streamlit.

**En cours :** `evaluation/ragas_eval.py`. RAGAS entre en conflit de
dépendances avec LangGraph (versions incompatibles de `langchain-core`) dans
le même environnement Python. Deux options à trancher :
1. Environnement virtuel séparé dédié à l'évaluation (garde le vrai RAGAS)
2. Évaluateur maison plus simple, sans RAGAS, appelant directement Ollama

`evaluation/golden_dataset.py` est prêt (structure du jeu de test à
compléter avec de vraies questions/réponses de référence une fois le système
testé sur les données réelles).

**Non couvert par ce projet :** transcription audio→texte (les transcriptions
sont déjà en base), authentification de l'API, déploiement en production.