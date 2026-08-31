import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import requests

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config


def _build_messages(prompt: str, system: str | None) -> list[dict[str, str]]:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return messages


# ---------------------------------------------------------------------------
# Rate limiting proactif pour Groq (fenêtre glissante de 60s, RPM + TPM)
# ---------------------------------------------------------------------------
# Chaque entrée : (timestamp, tokens_estimés_ou_réels)
_groq_call_log: deque[tuple[float, int]] = deque()


def _estimate_tokens(text: str) -> int:
    """Estimation grossière (≈4 caractères/token en français/anglais) --
    suffisante pour du throttling préventif, pas besoin d'un vrai
    tokenizer ici. On préfère surestimer légèrement plutôt que sous-
    estimer, pour rester du bon côté de la limite."""
    return max(1, len(text) // 4)


def _throttle_groq(estimated_request_tokens: int) -> None:
    """Avant chaque appel Groq, s'assure qu'on ne dépasse ni
    GROQ_RATE_LIMIT_RPM (nombre de requêtes/minute) ni GROQ_TPM_LIMIT
    (tokens/minute, souvent la limite réellement contraignante sur des
    prompts longs comme des transcriptions d'appels)."""
    now = time.time()
    while _groq_call_log and now - _groq_call_log[0][0] > 60:
        _groq_call_log.popleft()

    n_requests = len(_groq_call_log)
    tokens_used = sum(t for _, t in _groq_call_log)

    over_rpm = n_requests >= config.GROQ_RATE_LIMIT_RPM
    over_tpm = tokens_used + estimated_request_tokens > config.GROQ_TPM_LIMIT

    if (over_rpm or over_tpm) and _groq_call_log:
        wait_seconds = 60 - (now - _groq_call_log[0][0]) + 0.5
        if wait_seconds > 0:
            reason = "tokens/min" if over_tpm else "requêtes/min"
            print(f"[llm] limite Groq atteinte ({reason}), pause de {wait_seconds:.1f}s...")
            time.sleep(wait_seconds)
            # après la pause, on nettoie à nouveau la fenêtre avant de continuer
            now = time.time()
            while _groq_call_log and now - _groq_call_log[0][0] > 60:
                _groq_call_log.popleft()

    _groq_call_log.append((time.time(), estimated_request_tokens))


def _update_last_token_count(actual_tokens: int) -> None:
    """Remplace l'estimation de tokens de la dernière requête par le vrai
    total renvoyé par l'API (champ `usage.total_tokens`), pour que le
    throttle des appels suivants soit basé sur des chiffres réels plutôt
    que sur l'estimation grossière initiale."""
    if _groq_call_log:
        ts, _ = _groq_call_log[-1]
        _groq_call_log[-1] = (ts, actual_tokens)


# ---------------------------------------------------------------------------
# Backend Ollama (local)
# ---------------------------------------------------------------------------
def _generate_ollama(prompt: str, system: str | None, model: str, temperature: float) -> str:
    resolved_model = model or config.OLLAMA_MODEL
    payload = {
        "model": resolved_model,
        "messages": _build_messages(prompt, system),
        "stream": False,
        "options": {"temperature": temperature},
    }
    try:
        response = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=config.OLLAMA_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(
            f"Impossible de contacter Ollama sur {config.OLLAMA_BASE_URL}. "
            f"Vérifiez qu'Ollama tourne (`ollama serve` ou l'application Ollama "
            f"ouverte) et que le modèle est téléchargé (`ollama pull {resolved_model}`)."
        ) from e
    return response.json()["message"]["content"]


def _ollama_available() -> bool:
    try:
        r = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


def list_installed_models() -> list[str]:
    """Liste les modèles Ollama déjà téléchargés localement (n'a de sens
    qu'en mode LLM_PROVIDER="ollama")."""
    r = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


# ---------------------------------------------------------------------------
# Backend Groq (API gratuite, compatible OpenAI)
# ---------------------------------------------------------------------------
def _generate_groq(prompt: str, system: str | None, model: str, temperature: float) -> str:
    if not config.GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY manquant dans .env. Créez une clé gratuite sur "
            "https://console.groq.com/keys puis ajoutez GROQ_API_KEY=... à votre .env."
        )

    messages = _build_messages(prompt, system)
    payload = {
        "model": model or config.GROQ_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": config.GROQ_MAX_OUTPUT_TOKENS,
    }
    headers = {"Authorization": f"Bearer {config.GROQ_API_KEY}"}

    # Estimation avant envoi (prompt + system + marge pour la réponse) --
    # affinée après coup avec le vrai total renvoyé par l'API.
    prompt_tokens_estimate = _estimate_tokens(prompt) + _estimate_tokens(system or "")
    estimated_total = prompt_tokens_estimate + config.GROQ_MAX_OUTPUT_TOKENS

    for attempt in range(1, config.GROQ_MAX_RETRIES + 1):
        _throttle_groq(estimated_total)

        try:
            response = requests.post(
                f"{config.GROQ_BASE_URL}/chat/completions",
                json=payload,
                headers=headers,
                timeout=config.GROQ_TIMEOUT_SECONDS,
            )
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError("Impossible de contacter l'API Groq. Vérifiez votre connexion internet.") from e

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            wait = float(retry_after) if retry_after else min(2 ** attempt, 60)
            if attempt < config.GROQ_MAX_RETRIES:
                print(f"[llm] 429 reçu de Groq (tentative {attempt}/{config.GROQ_MAX_RETRIES}), "
                      f"nouvelle tentative dans {wait:.1f}s...")
                time.sleep(wait)
                continue
            raise RuntimeError(
                "Quota Groq dépassé de façon persistante après plusieurs tentatives. "
                "Attendez quelques minutes avant de relancer, ou réduisez GROQ_RATE_LIMIT_RPM/"
                "GROQ_TPM_LIMIT dans config.py si vous exécutez plusieurs scripts en parallèle."
            )

        try:
            response.raise_for_status()
        except requests.exceptions.HTTPError as e:
            raise RuntimeError(f"Erreur API Groq ({response.status_code}) : {response.text[:200]}") from e

        data = response.json()
        actual_tokens = data.get("usage", {}).get("total_tokens")
        if actual_tokens:
            _update_last_token_count(actual_tokens)  # affine le throttle pour les appels suivants

        return data["choices"][0]["message"]["content"]

    raise RuntimeError("Échec de génération Groq après plusieurs tentatives.")  # ne devrait pas être atteint


def _groq_available() -> bool:
    return bool(config.GROQ_API_KEY)


# ---------------------------------------------------------------------------
# Interface publique unifiée
# ---------------------------------------------------------------------------
def generate(
    prompt: str,
    system: str | None = None,
    model: str | None = None,
    temperature: float = config.OLLAMA_TEMPERATURE,
) -> str:
    """Génère une réponse via le backend configuré (config.LLM_PROVIDER)."""
    if config.LLM_PROVIDER == "groq":
        return _generate_groq(prompt, system, model, temperature)
    return _generate_ollama(prompt, system, model, temperature)


def is_available() -> bool:
    """Vérifie que le backend configuré est utilisable, sans lancer de
    génération (utile pour un healthcheck avant un traitement long)."""
    if config.LLM_PROVIDER == "groq":
        return _groq_available()
    return _ollama_available()


if __name__ == "__main__":
    print(f"[llm] backend actif : {config.LLM_PROVIDER}")
    if not is_available():
        if config.LLM_PROVIDER == "groq":
            print("[llm] GROQ_API_KEY manquant ou vide dans .env.")
        else:
            print(f"[llm] Ollama ne répond pas sur {config.OLLAMA_BASE_URL}.")
            print("[llm] Lancez l'application Ollama, ou `ollama serve` en ligne de commande.")
        sys.exit(1)

    if config.LLM_PROVIDER == "ollama":
        print(f"[llm] modèles installés : {list_installed_models()}")

    prompt = sys.argv[1] if len(sys.argv) > 1 else "Dis bonjour en une phrase."
    print(f"[llm] prompt : {prompt!r}\n")

    answer = generate(prompt)
    print(answer)