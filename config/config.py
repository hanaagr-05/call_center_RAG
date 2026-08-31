import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Connexion MySQL (lu depuis .env)
# ---------------------------------------------------------------------------
MYSQL_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", 3306)),
    "user": os.getenv("MYSQL_USER", "root"),
    "password": os.getenv("MYSQL_PASSWORD", ""),
    "database": os.getenv("MYSQL_DATABASE", "call_center_db"),
}

# ---------------------------------------------------------------------------
# Schéma réel de la table `calls` — colonnes brutes uniquement
# ---------------------------------------------------------------------------
CALLS_TABLE = "calls"

# --- Identifiants / relations (métadonnées de filtrage) ---
COL_CALL_ID = "id"
COL_AGENT_ID = "agent_id"

# --- Dates ---
COL_RECORDED_AT = "recorded_at"
COL_CREATED_AT = "created_at"  # utilisé en secours si recorded_at est NULL

# --- Contenu brut ---
COL_TRANSCRIPT_JSON = "transcript"
COL_DURATION = "duration"

# ---------------------------------------------------------------------------
# Structure attendue à l'intérieur du JSON de transcription
# Format observé : [{"text": "...", "time": "00:03", "speaker": "agent"|"client"|...}, ...]
# ---------------------------------------------------------------------------
JSON_KEY_SPEAKER = "speaker"
JSON_KEY_TEXT = "text"
JSON_KEY_TIME = "time"

SPEAKER_MAP = {
    "agent": "agent", "a": "agent", "operator": "agent",
    "client": "client", "c": "client", "customer": "client", "caller": "client",
}

# ---------------------------------------------------------------------------
# Reranking (retrieval/reranker.py)
# ---------------------------------------------------------------------------
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"  # multilingue, cohérent avec BGE-M3
RERANKER_DEVICE = "cpu"
RERANK_TOP_K = 5  # nombre de chunks gardés après reranking, envoyés au LLM

# ---------------------------------------------------------------------------
# Recherche hybride (retrieval/hybrid_search.py)
# ---------------------------------------------------------------------------
# Constante RRF standard (voir papier original Cormack et al. 2009) : évite
# qu'un rang #1 écrase totalement les autres, sans trop aplatir les écarts.
RRF_K = 60
HYBRID_DENSE_TOP_K = 20    # combien de résultats on tire de Qdrant avant fusion
HYBRID_SPARSE_TOP_K = 20   # combien de résultats on tire de BM25 avant fusion
HYBRID_FINAL_TOP_K = 10    # combien de résultats fusionnés on retourne au final

# ---------------------------------------------------------------------------
# Retrieval — BM25 (retrieval/bm25_index.py)
# ---------------------------------------------------------------------------
BM25_INDEX_FILE = "bm25_index.pkl"
# Mots vides supprimés avant indexation, pour ne pas polluer le score BM25
# avec des mots très fréquents et peu informatifs (fr/en/ar de base).
BM25_STOPWORDS = {
    "fr": {"le", "la", "les", "de", "des", "du", "un", "une", "et", "à", "est",
           "que", "qui", "pour", "dans", "avec", "ce", "se", "vous", "je", "il",
           "elle", "on", "ne", "pas", "au", "aux", "en", "sur", "par", "plus"},
    "en": {"the", "a", "an", "and", "or", "is", "are", "to", "of", "in", "on",
           "for", "with", "this", "that", "it", "you", "i", "we", "was", "be"},
}
ANONYMIZE_PII = True
MIN_TURN_CHARS = 2

# Statuts possibles attribués à un appel après classification (call_status) :
#   "empty"        -> transcript NULL ou "[]", aucun tour exploitable
#   "voicemail"     -> transcript non vide mais reconnu comme messagerie vocale
#   "conversation"  -> échange réel agent/client à traiter normalement
CALL_STATUS_EMPTY = "empty"
CALL_STATUS_VOICEMAIL = "voicemail"
CALL_STATUS_CONVERSATION = "conversation"

# Un appel est classé "voicemail" si son transcript est court (peu de tours)
# ET contient un des indices ci-dessous (répondeur, boîte vocale...).
VOICEMAIL_MAX_TURNS = 3
VOICEMAIL_KEYWORDS = [
    # français
    "boîte vocale", "boite vocale", "messagerie vocale", "laissez un message",
    "veuillez laisser un message", "n'est pas disponible",
    # anglais
    "voicemail", "leave a message", "leave your message", "is not available",
    "please leave a message", "has been forwarded to voicemail",
    "can't take your call", "cannot take your call", "reached the voicemail",
    # arabe / tunisien (translittéré, courant dans les répondeurs automatiques)
    "غير متوفر", "الرسالة الصوتية", "اترك رسالة",
]

# Langues gérées ; tout le reste est étiqueté "unknown"
LANG_FRENCH = "fr"
LANG_ENGLISH = "en"
LANG_ARABIC = "ar"        # inclut l'arabe standard et le dialecte tunisien en écriture arabe
LANG_MIXED = "mixed"      # plusieurs langues détectées dans le même tour
LANG_UNKNOWN = "unknown"

# Regex Unicode pour détecter la présence de caractères arabes (fiable même
# pour un dialecte non standard, contrairement à langdetect sur peu de mots)
ARABIC_UNICODE_RANGES = [(0x0600, 0x06FF), (0x0750, 0x077F), (0x08A0, 0x08FF)]

# En dessous de ce nombre de caractères, langdetect n'est pas fiable pour
# distinguer français/anglais -> on retombe sur LANG_UNKNOWN plutôt que
# de risquer un mauvais tag.
MIN_CHARS_FOR_LANGDETECT = 8

# ---------------------------------------------------------------------------
# Anonymisation PII (regex simples, à affiner selon vos données réelles)
# ---------------------------------------------------------------------------
PII_PATTERNS = {
    "PHONE": r"(?:\+?\d[\d\s.\-]{7,}\d)",
    "EMAIL": r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
}

# ---------------------------------------------------------------------------
# Chunking (preprocessing/chunking.py)
# ---------------------------------------------------------------------------
CHILD_CHUNK_TURNS = 6
CHILD_CHUNK_OVERLAP = 2
CHILD_CHUNK_MAX_CHARS = 1200
# Statuts pour lesquels on ne fait PAS de chunking enfant détaillé
# (rien d'exploitable à découper finement) : un seul chunk minimal suffit.
NO_DETAILED_CHUNKING_STATUSES = {CALL_STATUS_EMPTY, CALL_STATUS_VOICEMAIL}

# ---------------------------------------------------------------------------
# Embeddings (embeddings/embedding_model.py)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME = "BAAI/bge-m3"
EMBEDDING_DEVICE = "cpu"
EMBEDDING_BATCH_SIZE = 16
# BGE-M3 recommande un préfixe pour les requêtes de recherche (pas pour les
# documents indexés) afin d'améliorer la qualité du retrieval asymétrique.
EMBEDDING_QUERY_PREFIX = ""  # BGE-M3 n'a pas besoin de préfixe, contrairement à BGE v1.5
# Sauvegarde progressive : après combien de chunks traités on écrit sur
# disque, pour pouvoir reprendre là où on s'était arrêté si le script est
# interrompu plutôt que de tout reperdre après potentiellement des heures
# de calcul sur 4000+ appels.
EMBEDDING_CHECKPOINT_EVERY = 200

# ---------------------------------------------------------------------------
# Vectorstore (vectorstore/qdrant.py) — mode local, fichier sur disque
# ---------------------------------------------------------------------------
QDRANT_PERSIST_DIR = "data/qdrant_db"
QDRANT_COLLECTION_NAME = "call_transcripts"
QDRANT_DISTANCE = "cosine"  # cohérent avec normalize_embeddings=True côté embeddings

# ---------------------------------------------------------------------------
# LLM (llm/ollama.py)
# ---------------------------------------------------------------------------
OLLAMA_MODEL = "mistral"
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_TEMPERATURE = 0.2   # bas -> réponses factuelles et reproductibles, pas créatives
OLLAMA_TIMEOUT_SECONDS = 120

# Bascule entre génération locale (Ollama) et API gratuite (Groq).
# "ollama" -> local, gratuit, données jamais envoyées à un tiers, mais lent sur CPU
# "groq"   -> API gratuite (aucune carte bancaire requise), rapide (LPU), quota limité
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")  # llama-3.3-70b-versatile déprécié par Groq
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_TIMEOUT_SECONDS = 60
# Quota gratuit Groq : 30 requêtes/minute. On se fixe une marge en dessous
# (28) pour absorber les petites imprécisions de timing sans jamais taper
# le vrai plafond côté serveur.
GROQ_RATE_LIMIT_RPM = 28
GROQ_MAX_RETRIES = 5
# openai/gpt-oss-120b sur le tier gratuit : ~8000 tokens/minute, une limite
# bien plus contraignante que les 30 requêtes/minute pour des prompts longs
# (transcriptions d'appels). On se garde une marge de sécurité en dessous.
GROQ_TPM_LIMIT = 7000
# Plafonne la taille de la réponse générée : réduit la consommation de
# tokens ET rend le budget TPM prévisible (sinon on ne connaît la vraie
# taille de la réponse qu'après coup).
GROQ_MAX_OUTPUT_TOKENS = 500

# ---------------------------------------------------------------------------
# Évaluation (evaluation/ragas_eval.py) — évaluateur maison, sans ragas
# ---------------------------------------------------------------------------
EVAL_RESULTS_FILE = "evaluation_results.json"

# ---------------------------------------------------------------------------
# API (api/main.py)
# ---------------------------------------------------------------------------
API_HOST = "0.0.0.0"
API_PORT = 8000

# ---------------------------------------------------------------------------
# Monitoring (monitoring/logger.py, monitoring/cache.py)
# ---------------------------------------------------------------------------
QUERY_LOG_FILE = "query_log.jsonl"
CACHE_FILE = "response_cache.jsonl"
CACHE_ENABLED = True

# ---------------------------------------------------------------------------
# Agent (rag/agent.py) — questions analytiques multi-appels
# ---------------------------------------------------------------------------
AGENT_MAX_ITERATIONS = 3       # sécurité anti-boucle infinie
AGENT_CHUNKS_PER_SUBQUERY = 8  # top_k de retrieval pour chaque sous-question
AGENT_MAX_CHUNKS_TOTAL = 40    # limite globale avant synthèse (contexte LLM)

# ---------------------------------------------------------------------------
# Prompts / génération (rag/prompts.py, rag/chain.py)
# ---------------------------------------------------------------------------
ANSWER_SYSTEM_PROMPT = (
    "Tu es un assistant d'analyse pour un centre d'appels. Tu réponds "
    "UNIQUEMENT à partir des extraits d'appels fournis en contexte. "
    "Si le contexte ne contient pas l'information demandée, dis-le "
    "clairement au lieu d'inventer une réponse. Cite toujours le numéro "
    "de l'extrait ([1], [2]...) qui justifie chaque affirmation."
)

# ---------------------------------------------------------------------------
# Sortie fichiers intermédiaires
# ---------------------------------------------------------------------------
DATA_DIR = "data"
CALLS_CACHE_FILE = "calls_raw.jsonl"
CLEANED_CACHE_FILE = "calls_cleaned.jsonl"
CHUNKS_OUTPUT_FILE = "chunks.jsonl"