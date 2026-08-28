import sys
from pathlib import Path
from typing import Any

import requests

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import config


def generate(
    prompt: str,
    system: str | None = None,
    model: str = config.OLLAMA_MODEL,
    temperature: float = config.OLLAMA_TEMPERATURE,
) -> str:
    """Envoie un prompt à Ollama et retourne la réponse texte complète
    (pas de streaming -- plus simple à intégrer dans le reste du pipeline,
    quitte à perdre l'affichage progressif token par token)."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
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
            f"ouverte) et que le modèle '{model}' est téléchargé (`ollama pull {model}`)."
        ) from e

    data = response.json()
    return data["message"]["content"]


def is_available() -> bool:
    """Vérifie qu'Ollama répond, sans lancer de génération (utile pour un
    healthcheck avant de lancer un traitement long sur tout le corpus)."""
    try:
        r = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


def list_installed_models() -> list[str]:
    """Liste les modèles déjà téléchargés localement via `ollama pull`."""
    r = requests.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=5)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


if __name__ == "__main__":
    if not is_available():
        print(f"[ollama] Ollama ne répond pas sur {config.OLLAMA_BASE_URL}.")
        print("[ollama] Lancez l'application Ollama, ou `ollama serve` en ligne de commande.")
        sys.exit(1)

    prompt = sys.argv[1] if len(sys.argv) > 1 else "Dis bonjour en une phrase."
    print(f"[ollama] modèles installés : {list_installed_models()}")
    print(f"[ollama] prompt : {prompt!r}\n")

    answer = generate(prompt)
    print(answer)